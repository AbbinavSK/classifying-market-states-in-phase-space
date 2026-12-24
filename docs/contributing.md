# Contributing

For researchers and AI agents changing code or data in this repository.

## Code style

These rules follow the original author's code. Match them in `src/`, `stages/` and `checks/`:

- Plain functions only, no classes, no type hints.
- Computation in explicit loops that append to lists (`H_values = []` ... `H_values.append(H)`) by default. Vectorised code only where a loop is the run's bottleneck, and then a test pins it to the loop's answer (`test_vectorised_features_match_loops`). Short comprehensions are fine for labels, column lists and table rows.
- DataFrames are built column by column (`dataset["Col"] = values`).
- Every module opens with a one-line docstring saying what it holds; the outputs are listed in `docs/data.md`, not in the code.
- Comments only for a why the code cannot show (a pitfall, a unit, a source, a shape), never to restate the code or a function's name. `config.py` keeps one short comment per parameter that needs one.
- `snake_case` names. Matrix symbols follow the maths (`C`, `D`, `Cm`, `Cgr`, `H`).
- Formatted with `ruff format` and imports sorted with `ruff check --select I --fix`, at 120 characters (settings in `pyproject.toml`; ruff is not a pinned dependency). `ruff check` must pass.
- British English in comments and docs.
- Figures are drawn with the Scientific Reports style of `src/style.py` (`style.figure` at `WIDTH_1COL` or `WIDTH_2COL`, `style.label_panels`) and saved with `style.save` (PDF and 300 dpi PNG), never shown. Text is 7 pt everywhere (sub- and superscripts in maths 5 pt, the smallest printed size): don't pass `fontsize`, except the 6 pt shares in four-state transition matrices, which otherwise overflow their cells. `style.TITLES = False` drops the overall titles (`figures.py` sets it: the paper's captions replace them), and `style.table_tex` sets the header row in bold.
- Text printed to the console is ASCII (the Windows console is cp1252).
- Internal consistency checks use `assert` (a stage stops on a broken assumption); `python -O` would skip them, so never run the pipeline with `-O`.

## Where code goes

- Every parameter and path is in `config.py`. Don't set a number anywhere else.
- A function used in more than one place goes in `src/`, in the module for its topic.
- A stage holds only the analysis flow. It reads `data/processed/` and writes `results/`; only `compute` writes `data/processed/`. Stages talk to each other only through files.
- Cache files are loaded when they exist and print `loaded <path>`.
- `compute` records the settings behind each cell's caches in `params.json` (`src/data.py`, `cache_params`). Every stage stops when `config.py` or the price panel no longer matches them; `docs/data.md` lists which caches each setting affects. Delete those caches and `params.json`, then run `compute`. A change to the code that writes the caches (`CACHE_SOURCES`: `src/data.py`, `src/eigen.py`, `src/features.py`) is detected through their hashes in `params.json`, even a change to whitespace or a comment; a change to a stage file or to the rest of `src/` is not, and neither is a change to the Part 4 settings for the stages that read `states_labels.csv` (Part 6 refits the main cell and stops; Parts 5 and 7 do not), so rerun from `states` after one (`run.py --full` does).
- No notebooks. Pipeline code is `.py` files with `# %%` cells.
- `checks/` holds only `preflight.py` (run first by `run.py`) and `regression.py`. The one-off download of `data/raw/` is `src/download.py`, run by `python -u run.py --download`.
- Unit tests go in `tests/test_core.py`: one `test_` function per property, on small inputs with a known answer, plain `assert`, no data files. A new formula or guard gets a test there.

## Running

Use the environment of `environment.yml` (Python 3.13.5 with the pins of `requirements.txt`), from the repo root:

```bash
python -u tests/test_core.py                       # the unit tests (seconds, no data)
python -u run.py --download                        # data/raw/, once; keeps the files that exist
python -u checks/preflight.py                      # the inputs, the pins, writable folders
python -u run.py                                   # every stage, market and scale
python -u run.py --market SP500 --scale 1M         # one cell
python -u run.py --stage states                    # one stage
python -u report.py                                # reports/story.md
python -u figures.py                               # results/paper/
python -u run.py --full                            # every step, every market and scale, then the regression check
python -u run.py --full --fresh                    # the same after deleting the caches and results
```

Partial runs (a stage, a market, a scale) are for development: they mark `results/run_manifest.json` `partial`, and
only a `--full` run in which every step passed marks it `complete`. `--full` refuses `--market` and `--scale`, so a
complete run always covers every market and scale. An interrupted `--full` leaves the manifest `running`; run it again
and the caches already written are loaded.

Run times are written to `results/run_times.csv`, and a record of each run to `results/run_manifest.json`. With empty caches, `metrics.csv` dominates: it is slow to rebuild (one Markowitz solve, graph and persistence diagram per epoch). The whole run, and a run from scratch, are in `README.md` ("Run from scratch").

## Adding a stage

1. Add `stages/<name>.py` with a module docstring listing its outputs and a public `run(market, scale)`; any helper it alone needs starts with `_`.
2. Register it in `STAGES` in `run.py`, in story order.
3. If `report.py` should show it, add a part there.

## Adding a market

1. Put the price panel in `data/raw/` with the layout described in `docs/data.md`: `Date` in `%d-%m-%Y`, then one price column per stock. Drop any stock with a constant price inside an epoch.
2. Register it in `MARKETS` in `config.py`: `{"prices": "<file>.csv"}`, with `"first date"` to start it later than its file. The panel must be complete (no missing prices); `log_returns` stops otherwise. `INDEX_FILE` must have a close on each of its dates (`checks/preflight.py`).
3. `python -u run.py --market <name>`, then `python -u report.py`.

## Adding a scale

Add it to `SCALES` in `config.py` as `"<name>": (M, shift)`, keeping the 22/5 overlap ratio, then `python -u run.py --scale <name>`. The block length and `k_max` follow from the rules in `config.py`.

## Tests and the regression check

`python -u tests/test_core.py` (seconds; pytest also collects it) checks the code against analytical results: the
eigen-entropy of equal correlations and of a rank-one matrix, the mode split, `mu`, the window of the index return, the
network and topology features on small graphs (the H0 bars as the spanning tree's edges), the minimum-variance portfolio
of two assets, the market conditions of a synthetic index (a drawdown still open at the end included), the bootstrap
indices and the intervals of Part 5, transitions (in section 7 within each run of an episode), the k rule of the BIC
figure, the risk score, the Granger test, the seed repeats, the out-of-sample blocks and scheme columns, the tech basket
rule, the benchmark rows against the `mu`-only fit, eigen-entropy edge cases, and the guards (the cache settings
and code hashes, unstamped caches, no git checkout, the panel rebuilt from a universe record and a download that loses a
ticker or a session, epochs aligned by `Date` and `End_Date`, a stale `mu`-only sidecar, the preflight input checks, the run
manifest status, Markdown pipes in `story.md`), and the vectorised features against plain loops: 59 tests.

`python -u checks/regression.py` must pass, with the tests, before any commit that touches `src/` or `stages/`. It checks, at every market and scale, that the caches are what the code computes now:

1. `eigen.csv` is recomputed (`mu`, `lambda_1`, `H`, `Hm`, `Hgr`, `x`, `y`) to < 1e-12, and `validation.csv` (validated markets) is recomputed exactly;
2. the first 5 epochs of `metrics.csv` are recomputed to < 1e-12. `Markowitz_Risk` passes when `|difference| <= 1e-3 × |value| + 1e-5` instead: its covariance matrix is singular (22 days, hundreds of stocks), and SCS stops at a tolerance, so values can differ by up to about 5e-6 between installs. The floor absorbs that; the relative part catches a 0.1% change on ordinary values;
3. the Part 4 F1 values of S&P 500 1M (every algorithm at every k of `K_VALUES`; a skipped cell must be flagged as skipped) are recomputed from the caches and compared with the `"main"` rows of `states_validation.csv`;
4. the saved results of Parts 5 to 7, the out-of-sample test and the dot-com against AI comparison are recounted from the saved labels with plain pandas: the `mu`-only states and their benchmark tables, the occupancies; per method and step (`TRANSITION_STEPS`) the T - h pairs, the persistence, the stay of each state and the moves between S1 and Sk; the runs in trading days; the crisis-state numerators and denominators by condition; the segments and end state of every named crisis and recovery; every difference of `benchmark_summary.csv`; the risk score's probabilities (each row sums to 1) and score; the AI basket's shared epochs and states against both markets' labels; the two baskets' epoch counts per condition; and the out-of-sample common rows and scores. It needs the outputs of a fresh run.

Not checked: bootstrap intervals, the fits themselves (only S&P 500 1M in check 3 and the refit of Part 6), the features beyond the first 5 epochs, the Granger tests, `report.py` and `figures.py`. `--quick` runs check 1 only; use it only for changes that can't affect checks 2 to 4. `--results` runs check 4 only (seconds), after a change to a stage after Part 4.

If you change results on purpose, say so in the commit message, delete the affected caches, re-run, and update `docs/methodology.md`.

## Git

- One logical change per commit, with a Conventional-Commits style message (`feat:`, `fix:`, `docs:`, `chore:`, `refactor:`).
- Commit `results/`, `reports/` and the `data/processed/` caches, so readers can see the results without running anything.
- Never commit `outputs/`, the price files of `data/raw/` (Yahoo's terms) or the PDFs of `docs/references/` (publishers' copyright); `.gitignore` keeps them out, with `paper/` (the manuscript, a repository of its own) and local notes.
- Stage files by name (`git add <path>`), never `git add -A`, and never `git clean` or `git reset --hard`: the ignored files are local work git cannot restore.
