# Financial Data Analysis: the eigen-entropy phase space

This project continues Chakraborti et al. (2021), "Phase separation and scaling in correlation structures of financial markets", on the S&P 500 (347 stocks, 2001 to November 2026), a basket of AI-related equities (100 stocks chosen by a rule fixed at the end of 2020, 2021 to November 2026) and a dot-com basket (100 stocks chosen by rule, 1996 to 2002), compared with the AI basket as the boom of its era. Daily returns are cut into overlapping epochs. Each epoch's correlation matrix gives three eigen-entropies, `H`, `Hm` (market mode) and `Hgr` (group and random part), and a point in the phase space `u = log10 |H − Hm|`, `v = log10 |H − Hgr|`.

## Research question

How are financial markets organised in this phase space, how do they move through it, how do normal, bubble, crisis and recovery conditions differ, and what persists across timescales and in a subsystem (AI-related equities)? See [docs/scope.md](docs/scope.md).

The pipeline runs at two timescales, 1M (22-day epochs, 5-day shift) and 1Q (66/15):

4. **States:** 12 features of each epoch (the 10 of the reference papers, `Hm` and `Hgr`), z-scored and reduced by a PCA to 95% of the variance, clustered by K-means, a Gaussian mixture and a Gaussian HMM at k = 2, 3, 4, the states S1 … Sk ordered by mean correlation `μ` and read in the phase space; validated against the VIX (S&P 500), with their profiles, transitions and residence times.
5. **Trajectories:** every epoch dated normal, bubble, crisis, recovery or unclassified from drawdowns of `^GSPC`, and the states and paths through the plane in each condition. The figures show `bubble` as "Run-up".
6. **A phase space risk score:** the expected state given `(u, v)`, from 0 (surely S1) to 1 (surely Sk), against `μ`, portfolio and index risk and the VIX, with Granger tests of which of the score and the VIX moves first (S&P 500).
7. **The AI subsystem:** the AI basket against the S&P 500 on the same epochs, in all and within each market condition.

Two checks: **out of sample**, the crisis state of the main cell refitted on the epochs before each year from 2018 and scored against the VIX on that year (S&P 500); and **dot-com against the AI basket**, each basket with its own states, compared per market condition (a description, not a forecast).

The generated numbers are in [reports/story.md](reports/story.md), the paper's figures and tables in `results/paper/`.

## Layout

```
config.py          every parameter and path
run.py             entry point
report.py          writes reports/story.md from results/ (numbers only)
figures.py         writes the paper's figures and tables to results/paper/ (and paper/ when present)
src/               shared functions: data, download, eigen, features, stats, plots, style (the Scientific Reports figure format)
stages/            compute (caches), states (Part 4), trajectories (Part 5), risk_score (Part 6), out_of_sample,
                   bubbles (dot-com against the AI basket), subsystem (section 7)
checks/            preflight.py (run first by run.py), regression.py (must pass before committing changes to src/ or stages/)
tests/             test_core.py: unit tests of the maths and the pipeline guards against known answers
data/raw/          fixed input data: the universe records (tracked); the price panels, ^GSPC (Index_Close.csv, from
                   1995, for every market) and VIX.csv (downloaded)
data/processed/    {MARKET}/{SCALE}/: eigen.csv, validation.csv (S&P 500), metrics.csv (the features), params.json
results/           {MARKET}/{SCALE}/ tables and figures (PDF and PNG), compare/ across markets and scales, paper/
reports/           story.md (generated)
docs/              mind map, scope, data dictionary, methodology, contributing guide, references
outputs/           the full_run_*.log of each run.py --full (git-ignored)
requirements.txt   every package pinned (environment.yml: the same pins, with Python 3.13.5)
LICENSE            MIT
CITATION.cff       how to cite the code and the paper
```

## Three ways to use the repository

1. **Browse the shipped evidence.** `results/`, `reports/story.md` and `results/paper/` are committed; nothing needs
   to be run. Check `results/run_manifest.json` first: its `status` must be `complete`, and its `git commit` names the
   code that wrote them. When the code has changed since (a later commit, or `params.json` that no longer matches),
   the shipped outputs describe the earlier code.
   The manifest and `reports/story.md` name commit `a5a2151` of 24 December 2026, which is in the private development
   history and not in this repository. Since that run only the drawing of the figures, the wording of labels, captions
   and documentation, and one unit test have changed; the figures were redrawn from the same results.
2. **Regenerate with the frozen inputs.** With price files whose SHA-256 values match [docs/data.md](docs/data.md),
   `python -u run.py --full --fresh` rebuilds every cache, result, report and figure and should reproduce the
   committed numbers.
3. **Reproduce approximately after a new download.** A fresh clone has the universe records but not the prices.
   `python -u run.py --download` rebuilds the panels from those records, but Yahoo revises adjusted closes and can drop
   a ticker's history, so the files and their hashes will differ, every stage stops on the cached `params.json`, and
   the numbers of a fresh run will be close to, not equal to, the committed ones. In a test download of 24 December
   2026 the main cell kept the committed state of 98% to 100% of the 1M epochs of the S&P 500 and the AI basket and of
   the AI 1Q epochs, but only 76% at S&P 500 1Q (its F1 against the VIX 0.472 instead of 0.533) and 89% and 77% in the
   dot-com basket ([docs/methodology.md](docs/methodology.md), Known caveats). The download stops, writing nothing,
   when a ticker of a universe record no longer comes back complete.

## Quickstart (a fresh clone)

```bash
conda env create -f environment.yml              # or, with Python 3.13.5: pip install -r requirements.txt
python -u tests/test_core.py                     # the unit tests (seconds, no data needed)
python -u run.py --download                      # data/raw/, once; keeps the files that exist
python -u checks/preflight.py                    # inputs, package pins, writable folders
python -u run.py --full --fresh                  # every cache, result, report and figure, then the regression check
```

Call the interpreter of that environment by its full path when `python` on the path is another one (on Windows it may
be the Microsoft Store stub). Every stage file has `# %%` cells, so it can also be run interactively in VS Code.

Other commands, once the caches match the inputs:

```bash
python -u run.py                                 # every stage, market and scale; existing caches are reused
python -u run.py --market SP500 --scale 1M       # one cell (stages only; --full refuses --market and --scale)
python -u run.py --stage states                  # one stage
python -u report.py                              # reports/story.md
python -u figures.py                             # results/paper/ (needs the caches and the index file of data/raw/)
python -u checks/regression.py                   # the regression check (--quick: eigen caches; --results: results)
```

## Data

The prices come from Yahoo Finance, whose terms restrict redistribution, so the repository does not include them. It
includes the universe records (`data/raw/{MARKET}_universe.csv`), the caches derived from the
prices (`data/processed/`) and every result. `python -u run.py --download` rebuilds the missing price panels from the
tickers the universe records include, and downloads `^GSPC` and the VIX. The SHA-256 values of the files behind the
results are in [docs/data.md](docs/data.md); every stage stops when a price, index or VIX file differs from the one
its caches were written with.

## What is compared

- Three markets: the S&P 500, the AI basket (2021 to 2026) and the dot-com basket (1996 to 2002), each at 1M
  and 1Q. The AI basket is a subsystem of the S&P 500 (section 7) and the boom set against the dot-com bubble: each
  basket gets its own states, chosen by the rule of its own era, and the stage compares them by market condition. The
  present boom is not assumed to be a bubble, and state S3 of one era is the highest-`μ` state of that era's own fit,
  not the same region of the feature space as S3 of the other.
- One reference built from `μ` alone: a Gaussian mixture fitted on `μ` alone (the `mu` feature set), scored against
  the VIX like the main features, in sample and out of sample, and set against the main cell's dynamics and condition
  shares in Part 5 (a descriptive comparator with state sizes of its own). It is not a generative null model.

## Limitations

In-sample fits for Parts 4 to 7 (out of sample only for the S&P 500 crisis state), overlapping epochs, conditions
dated with hindsight, survivors-only panels, a price-weighted index and states that are mostly `μ`. The full list is in
[docs/methodology.md](docs/methodology.md) (Known caveats).

## Run from scratch

```bash
python -u run.py --full --fresh
```

`--fresh` first deletes `data/processed/{MARKET}/{SCALE}/`, `results/{MARKET}/{SCALE}/` and `results/compare/`; it
stops, deleting nothing, if git shows uncommitted changes or ignored files there. Without git (a downloaded archive) it
cannot tell, so it stops: delete those folders by hand, then run `python -u run.py --full`. `data/raw/` is never
touched. Then, each as its own process, stopping at the first failure:

| Step | Writes |
|---|---|
| preflight | nothing (checks the input files, the index and VIX dates, the package pins, writable folders) |
| `compute` | `data/processed/{MARKET}/{SCALE}/`: `eigen.csv`, `validation.csv` (S&P 500), `metrics.csv`, `params.json` |
| `states` | `results/{MARKET}/{SCALE}/states_*`, `results/compare/states_*` |
| `trajectories` | `results/{MARKET}/{SCALE}/trajectories_*`, `results/compare/trajectories_*` |
| `risk_score` | `results/{MARKET}/{SCALE}/risk_score_*`, `results/compare/risk_score_tests.csv`, `risk_score_granger.csv` |
| `out_of_sample` | `results/SP500/{SCALE}/oos_*`, `results/compare/oos_validation.csv` |
| `bubbles` | `results/AI/{SCALE}/bubbles_*`, `results/compare/bubbles_*` |
| `subsystem` | `results/AI/{SCALE}/subsystem_*`, `results/compare/subsystem_shares.csv` |
| `report` | `reports/story.md` |
| `figures` | `results/paper/` |
| `regression` | nothing (the full `checks/regression.py`) |

The console output also goes to `outputs/full_run_{YYYYMMDD_HHMM}.log`, the times to `results/run_times.csv` and a
record of the run (commit, versions, input hashes, arguments, step times) to `results/run_manifest.json`. `compute`
dominates a fresh run: one Markowitz solve, graph and persistence diagram per epoch (the fresh run of 24 December
2026 took 21 min, compute 9 min of it).

If a run stops or is interrupted, `results/run_manifest.json` says so (`running`, or `failed at step …`) and keeps
the last complete run. Fix the cause and run `python -u run.py --full` again: the caches already written are loaded,
not recomputed. A run of single stages marks the manifest `partial`.

## Documentation

- [docs/mindmap.md](docs/mindmap.md): the whole project on one page (question, data, method, code, results, caveats)
- [docs/scope.md](docs/scope.md): what the pipeline builds, and what is out of scope
- [docs/data.md](docs/data.md): every data and results file and column
- [docs/methodology.md](docs/methodology.md): how each number is produced, and the known caveats
- [docs/contributing.md](docs/contributing.md): code style, adding a stage, a market or a scale, tests and the regression check, git
- [docs/references.md](docs/references.md): the papers the method follows
- [AGENTS.md](AGENTS.md): instructions for AI coding agents

## Licence and citation

The code is released under the MIT licence ([LICENSE](LICENSE)). If you use it, please cite the paper
([CITATION.cff](CITATION.cff)).

Version 1.0.0 is the version that produced the results of the paper; its archived copy and DOI are on the
release page of the repository.
