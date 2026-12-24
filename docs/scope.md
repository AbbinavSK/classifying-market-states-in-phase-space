# Research question and scope

This file states what the pipeline builds towards the paper's four research questions (listed in `docs/mindmap.md`).

## Question

How are financial markets organised in the eigen-entropy phase space of Chakraborti et al. (2021), how do they move through it, how does that differ between normal, bubble, crisis and recovery conditions, and what persists across timescales and in a subsystem (AI-related equities)?

The phase space is the plane `u = log10 |H − Hm|`, `v = log10 |H − Hgr|` (see `docs/methodology.md`). Machine learning, clustering, validation against the VIX and the risk score are tools for that question.

## The pipeline

`run.py` runs every stage for three markets, the S&P 500 (`SP500`, 347 stocks, 2001 to 30 November 2026), the AI basket (`AI`, 100 stocks chosen by rule, January 2021 to November 2026) and the dot-com basket (`TECH_DOTCOM`, 100 stocks chosen by rule, 1996 to 2002, used to analyse the dot-com bubble period), at two timescales with the 22/5 overlap ratio, 1M (22/5) and 1Q (66/15).

| Part | Stage | What it does | Manuscript |
|---|---|---|---|
| | `compute` | epochs, eigen-entropy, the phase space, the VIX validation table and the 10 features of the reference papers | §2 |
| 4 | `states` | the 12 features (the 10, `Hm` and `Hgr`), z-scored and reduced by a PCA to 95% of the variance, clustered by K-means, a Gaussian mixture and a Gaussian HMM at k = 2, 3, 4, states S1 … Sk ordered by mean `μ` and read in `(u, v)`; the state profile; validation of Sk against the VIX (S&P 500 only) with the `μ`-only reference and a seed check; transitions and residence times; time drift | §3, §4 |
| 5 | `trajectories` | every epoch dated normal, bubble, crisis (nested crises included), recovery or unclassified from drawdowns of `^GSPC`; the state shares and transitions per condition, the paths of the episodes through `(u, v)` | §5 |
| 6 | `risk_score` | the phase space risk score, the expected state under `P(S_i \| u, v)` from one Gaussian per state, against `μ`, Markowitz risk, GARCH volatility and the VIX; Granger tests of the score and the VIX (S&P 500) | §3.5 |
| check | `out_of_sample` | the main cell refitted on the epochs before each year from 2018 (walk-forward) and once before 2018 (split), scored against the VIX on the unseen epochs, with `μ` alone as the reference (S&P 500) | Table 2, SI |
| bubbles | `bubbles` | the dot-com basket against the AI basket, each with its own states: state shares, `μ`, transitions and residence per market condition of the index; a description, not a forecast | main text, SI |
| §7 | `subsystem` | the AI basket against the S&P 500 on the epochs they share: positions, `μ`, state shares, transitions and the state each is in, in all and within each market condition | §7 |

The main cell is the Gaussian mixture at k = 3, chosen after the first results, for its stability; every other cell and k is reported as a check.

`figures.py` writes the figures and tables of the paper (`results/paper/`), `report.py` the numbers of every stage (`reports/story.md`).

The comparison of the dot-com basket and the AI basket is part of the main analysis, not an appendix: it asks whether the states move through the AI boom as they moved through the dot-com bubble. Each basket is chosen by the rule of its own boom, so a difference may come from the rule as well as the era. It describes; it does not call the present boom a bubble, and each basket's S1 to S3 are numbered by `μ` within its own fit, so a state number names a rank in that era, not the same region of the feature space in both.

## Two references built from `μ` alone

The states are mostly `μ` (`docs/methodology.md`), so the pipeline asks how much the other features add. Two references answer two different questions, and both are kept:

- **The `μ`-only mixture** (the feature set `"mu"`): the same Gaussian mixture fitted on `μ` alone, scored against the VIX beside the main features, in sample (Part 4) and on unseen epochs (out of sample). It asks whether the other features improve the recognition of stress over a model of `μ` alone.
- **The `μ`-only mixture against the states** (`benchmark_*.csv`): the Gaussian mixture of `μ` alone (the reference of the VIX check), compared with the states on persistence, moves between the extremes, residence times and condition shares. It asks how much of the states' dynamics `μ` alone already gives. A descriptive comparator with state sizes of its own, not a generative null model: it says nothing about what the dynamics would be by chance.

## Out of scope

- A study of the information beyond the mean correlation `μ`; here the two `μ` references above are checks of the states, not a model of that information.
- Learned representations of the correlation networks or matrices; Part 4 uses the hand-built features of the reference papers, `Hm` and `Hgr`, as given, with no feature selection or engineering.
- Clustering anything other than the feature space.
- A generative null model for persistence (for example, surrogate series with the same `μ` dynamics): transitions and residence times are described, and compared only with the `μ`-only mixture, not tested.
- Forecasting: the risk score is same-epoch and in-sample, and the tech comparison describes the two eras without predicting a bubble. The Granger tests of the score and the VIX (Part 6) describe which moves first and make no forecast; score against `μ` is not tested (circular).
- A non-AI technology control and size-matched random portfolios for §7.
- Further markets.
