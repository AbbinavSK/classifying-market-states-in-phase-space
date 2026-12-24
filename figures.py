"""The figures and tables of the paper and its Supplementary Information, listed in docs/data.md."""

# %%
import os
import shutil
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from scipy.stats import spearmanr

from config import (
    AI_CAP_DATE,
    AI_N,
    AI_PLATFORMS,
    AI_PREFILTER_CAP,
    AI_PREFILTER_IPO,
    AI_TIERS,
    ALGORITHMS,
    B_F1,
    B_PERIODS,
    BENCHMARK_MIN_COUNT,
    BENCHMARK_MIN_VALID,
    BUBBLE_MARKETS,
    COMPARE_DIR,
    DATA_END,
    DATA_START,
    GRANGER_MAX_LAG,
    K_RULE_BIC,
    K_VALUES,
    MAIN_FEATURES,
    OOS_FIRST_YEAR,
    PATH_STEP,
    PCA_VARIANCE,
    RAW_DIR,
    RESULTS_DIR,
    ROOT,
    SCALES,
    SUBSYSTEM,
    SUBSYSTEM_MARKET,
    TRAJECTORY_CELL,
    TRAJECTORY_K,
    TRANSITION_STEPS,
    VALIDATION_MARKETS,
    VIX_CRISIS,
    block_length,
    k_max,
    processed_dir,
    results_dir,
)
from src import plots, style
from src.data import EVENTS, check_cache_params, load_index
from src.eigen import phase_coordinates
from src.plots import HALO, condition_name, crisis_runs, later, state_legend_handles
from src.stats import (
    choose_k,
    density_maxima,
    feature_space,
    fit_scaling,
    gmm_bic,
    market_conditions,
    phase_density,
    phase_score,
    same_epochs,
    scaling_curve,
    score_field,
    state_gaussians,
)
from src.style import LINE_WIDTH, MM, WIDTH_1COL, WIDTH_2COL, figure, label_panels, save, state_colours, table_tex

# the BIC figure's mixtures initialise with K-means, which warns harmlessly on Windows with MKL
warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")

PAPER_DIR = os.path.join(RESULTS_DIR, "paper")
OVERLEAF_DIR = os.path.join(ROOT, "paper")
NAMES = [f"S{s + 1}" for s in range(TRAJECTORY_K)]
MAIN = f"{TRAJECTORY_CELL} k{TRAJECTORY_K}"
MU_ONLY = f"mu-only {TRAJECTORY_CELL} k{TRAJECTORY_K}"
BENCHMARK_METHODS = [MAIN, MU_ONLY]
MARKET = "SP500"
MARKET_NAMES = {"SP500": "S&P 500", "AI": "AI basket", "TECH_DOTCOM": "Dot-com basket"}
MARKET_COLOURS = {"SP500": "tab:blue", "AI": "tab:orange", "TECH_DOTCOM": "tab:green"}
PAPER_MARKETS = ["SP500", "AI"]  # the BIC figure and the Supplementary figures
SCALE_MARKERS = {"1M": "o", "1Q": "s"}
CONDITIONS = ["normal", "bubble", "crisis", "recovery"]  # unclassified epochs are in the tables only
PATH_EPISODES = ["crisis Lehman", "recovery Lehman", "crisis COVID"]  # and the longest normal run
CELL_NAMES = {"kmeans": "K-means", "gmm": "Gaussian mixture", "hmm": "HMM"}
N_FEATURES = len(MAIN_FEATURES)
PCA_TEXT = f"{PCA_VARIANCE:.0%}".replace("%", "\\%")
BLOCKS = {block_length(scale) for scale in SCALES}
assert len(BLOCKS) == 1, "the captions name one block length for every scale"
BLOCK = BLOCKS.pop()
BIC_LINEAR = 10  # the BIC axis is linear below this, logarithmic above
# the phase space axes of the paper, without the names u and v
X_LABEL = r"$\log_{10}|H - H_\mathrm{m}|$"
Y_LABEL = r"$\log_{10}|H - H_\mathrm{gr}|$"


def eigen_table(market, scale):
    check_cache_params(market, scale)
    return pd.read_csv(os.path.join(processed_dir(market, scale), "eigen.csv"), parse_dates=["Date", "End_Date"])


def labels_table(market, scale):
    return pd.read_csv(os.path.join(results_dir(market, scale), "states_labels.csv"), parse_dates=["Date", "End_Date"])


def main_rows(table, scale, algorithm=TRAJECTORY_CELL):
    keep = (table["Scale"] == scale) & (table["Market"] == MARKET) & (table["k"] == TRAJECTORY_K)
    if algorithm is not None:
        keep = keep & (table["algorithm"] == algorithm)
    return table[keep]


def state_points(ax, U, codes, colours, size, alpha=1.0):
    for s in range(len(colours)):
        here = codes == s
        if s == len(colours) - 1:
            # the highest state is too light for a white page, so its points have a dark rim
            ax.scatter(U[here, 0], U[here, 1], s=2.5 * size, color="0.25", linewidths=0, zorder=1.4)
            ax.scatter(U[here, 0], U[here, 1], s=size, color=colours[s], linewidths=0, zorder=1.5)
        else:
            ax.scatter(U[here, 0], U[here, 1], s=size, color=colours[s], alpha=alpha, linewidths=0)


def state_centre(ax, centre, colour):
    ax.scatter(
        *centre, marker="X", s=50, color=colour, edgecolor="black", linewidth=LINE_WIDTH, zorder=4, path_effects=HALO
    )


def tex(text):
    return str(text).replace("&", "\\&").replace("_", "\\_").replace("%", "\\%")


# %% Figure 1: the pipeline
def box(ax, x, y, width, height, text, colour="white"):
    ax.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=1.5",
            facecolor=colour,
            edgecolor="black",
            linewidth=LINE_WIDTH,
        )
    )
    ax.text(x, y, text, ha="center", va="center", linespacing=1.3)


def arrow(ax, start, end):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": "black",
            "linewidth": LINE_WIDTH,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 7,
        },
    )


def fig_pipeline(path):
    width, height = WIDTH_2COL / MM, 60
    fig, axes = figure(WIDTH_2COL, height * MM)
    ax = axes[0, 0]
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    widths = [20, 23, 24, 18, 27]
    gap = (width - sum(widths) - 1) / 4
    xs = []
    left = 0.5
    for w in widths:
        xs.append(left + w / 2)
        left += w + gap
    upper, lower, middle = 48, 12, 30
    tall, h = 55, 15
    data, states = "#dbe9f6", "#fde2c8"
    box(
        ax,
        xs[0],
        middle,
        widths[0],
        tall,
        f"Daily prices\n{DATA_START[:4]}–{DATA_END[:4]}\n"
        "\nepochs at\n1M and 1Q\n\ncorrelation\nmatrix $C$ and\nmean $\\mu$",
        data,
    )
    box(ax, xs[1], upper, widths[1], h, "Eigen-entropies\n$H$, $H_\\mathrm{m}$, $H_\\mathrm{gr}$")
    box(
        ax, xs[2], upper, widths[2], h, "Phase space\n$\\log_{10}|H - H_\\mathrm{m}|$\n$\\log_{10}|H - H_\\mathrm{gr}|$"
    )
    box(
        ax,
        xs[1],
        lower,
        widths[1],
        h,
        f"{N_FEATURES} features\ncorrelation, risk,\nnetwork, topology,\n$H_\\mathrm{{m}}$ and $H_\\mathrm{{gr}}$",
    )
    box(
        ax,
        xs[2],
        lower,
        widths[2],
        h,
        f"PCA ({PCA_VARIANCE:.0%}), then\nK-means, Gaussian\nmixture or HMM\n$k = 2, 3, 4$",
    )
    box(ax, xs[3], middle, widths[3], tall, "States\nS1 … Sk,\nordered by $\\mu$,\nread in the\nphase space", states)
    for y in [upper, lower]:
        arrow(ax, (xs[0] + widths[0] / 2, y), (xs[1] - widths[1] / 2, y))
        arrow(ax, (xs[1] + widths[1] / 2, y), (xs[2] - widths[2] / 2, y))
        arrow(ax, (xs[2] + widths[2] / 2, y), (xs[3] - widths[3] / 2, y))
    uses = [
        (51, "Market stress\nSk against the VIX\n(S&P 500)"),
        (37, "Risk score\nexpected state at\neach position"),
        (23, "Trajectories\nin normal, run-up,\ncrisis, recovery"),
        (9, "AI subsystem\nAI basket against\nthe S&P 500"),
    ]
    for y, text in uses:
        box(ax, xs[4], y, widths[4], 12, text, data)
        arrow(ax, (xs[3] + widths[3] / 2, y), (xs[4] - widths[4] / 2, y))
    save(fig, path)


# %% Figure 2: the phase space and the scaling
def fig_phase_space(path):
    fig, axes = figure(WIDTH_2COL, 0.7 * WIDTH_2COL, 2, 2)
    for column, scale in enumerate(SCALES):
        eigen = eigen_table(MARKET, scale)
        U = phase_coordinates(eigen)
        ax = axes[0, column]
        points = ax.scatter(U[:, 0], U[:, 1], c=eigen["mu"], cmap="plasma", s=2, linewidths=0, vmin=0, vmax=1)
        ax.set_xlabel(X_LABEL)
        ax.set_ylabel(Y_LABEL)
        ax.set_title(f"{MARKET_NAMES[MARKET]}, {scale}")

        ax = axes[1, column]
        mu = eigen["mu"].values
        d = eigen["H_minus_Hm"].values
        alpha, beta, r2 = fit_scaling(mu, d)
        ax.scatter(mu[d > 0], d[d > 0], s=2, color="grey", linewidths=0)
        grid = np.linspace(mu.min(), mu.max(), 200)
        ax.plot(grid, scaling_curve(grid, alpha, beta), color="black")
        # epochs with H <= Hm have no logarithm and are left out (none in this sample)
        ax.text(
            0.03,
            0.03,
            r"$\alpha e^{-\beta\mu}$"
            + "\n"
            + rf"$\alpha$ = {alpha:.2f}, $\beta$ = {beta:.2f}"
            + "\n"
            + rf"adj. $R^2$ = {r2:.2f}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
        )
        ax.set_yscale("log")
        ax.set_xlabel(r"Mean correlation $\mu$")
        ax.set_ylabel(r"$H - H_\mathrm{m}$")
        ax.set_title(f"{MARKET_NAMES[MARKET]}, {scale}")
    fig.colorbar(
        points,
        ax=axes[0, :],
        location="top",
        shrink=0.5,
        aspect=40,
        ticks=[0, 0.25, 0.5, 0.75, 1],
        label=r"Mean correlation $\mu$",
    )
    label_panels(axes.ravel())
    save(fig, path)


# %% Figure 3: one connected cloud
def fig_density(path):
    phase = {scale: phase_coordinates(eigen_table(MARKET, scale)) for scale in SCALES}
    # the axes of every scale pooled, so the panels share them
    pooled = np.vstack([phase[scale] for scale in SCALES])
    limits = (np.percentile(pooled, 0.5, axis=0) - 0.3, np.percentile(pooled, 99.5, axis=0) + 0.3)
    fig, axes = figure(WIDTH_2COL, 0.42 * WIDTH_2COL, 1, 2, sharex=True, sharey=True)
    axes = axes[0]
    for ax, scale in zip(axes, SCALES):
        U = phase[scale]
        uu, vv, density = phase_density(U, limits)
        ax.contourf(uu, vv, density, levels=15, cmap="viridis")
        ax.scatter(U[:, 0], U[:, 1], s=1, color="white", alpha=0.4, linewidths=0)
        for u, v, _ in density_maxima(uu, vv, density):
            ax.plot(u, v, marker="+", markersize=7, color="tab:red", markeredgewidth=LINE_WIDTH, path_effects=HALO)
        ax.set_xlim(limits[0][0], limits[1][0])
        ax.set_ylim(limits[0][1], limits[1][1])
        ax.set_xlabel(X_LABEL)
        ax.set_title(f"{MARKET_NAMES[MARKET]}, {scale}")
    axes[0].set_ylabel(Y_LABEL)
    label_panels(axes)
    save(fig, path)


def fig_s_bic(path):
    fig, axes = figure(WIDTH_1COL, 0.75 * WIDTH_1COL)
    ax = axes[0, 0]
    for scale in SCALES:
        for market in PAPER_MARKETS:
            U = phase_coordinates(eigen_table(market, scale))
            bic = gmm_bic(U, k_max(len(U)))
            k = choose_k(bic)
            ks = np.arange(1, len(bic) + 1)
            linestyle = "-" if scale == "1M" else "--"
            ax.plot(
                ks,
                bic - bic.min(),
                color=MARKET_COLOURS[market],
                linestyle=linestyle,
                marker=SCALE_MARKERS[scale],
                markersize=3,
                markerfacecolor="white",
                markevery=[i for i in range(len(ks)) if ks[i] != k],
                label=f"{MARKET_NAMES[market]} {scale}",
                zorder=3,
                clip_on=False,
            )
            # larger and under the open markers, so two scales at one point both show
            ax.plot(
                k,
                bic[k - 1] - bic.min(),
                marker=SCALE_MARKERS[scale],
                markersize=7,
                color=MARKET_COLOURS[market],
                zorder=2.5,
                clip_on=False,
            )
    ax.axhline(K_RULE_BIC, color="grey", linestyle=":", label=f"Within {K_RULE_BIC} of the minimum")
    ax.set_yscale("symlog", linthresh=BIC_LINEAR)
    ax.set_ylim(0, None)
    ax.set_xlabel("Gaussian components $k$")
    ax.set_ylabel("BIC $-$ minimum BIC")
    fig.legend(loc="outside lower center", ncol=2)
    save(fig, path)


def fig_s_benchmark(path):
    methods = [(MAIN, "Features", "-"), (MU_ONLY, "$\\mu$ only", "--")]
    fig, axes = figure(WIDTH_2COL, 0.8 * WIDTH_2COL, 3, 2 * len(TRANSITION_STEPS), height_ratios=[1, 1, 1.25])
    grid = axes[2, 0].get_gridspec()
    for ax in axes[2]:
        ax.remove()
    curves = [fig.add_subplot(grid[2, : len(TRANSITION_STEPS)]), fig.add_subplot(grid[2, len(TRANSITION_STEPS) :])]
    transitions = benchmark_table("benchmark_transitions.csv")
    runs = benchmark_table("benchmark_runs.csv")
    colours = state_colours(TRAJECTORY_K)
    image = None
    for r, scale in enumerate(SCALES):
        here = transitions[(transitions["Market"] == MARKET) & (transitions["Scale"] == scale)]
        j = 0
        for step in TRANSITION_STEPS:
            for method, label, _ in methods:
                cell = here[(here["method"] == method) & (here["step"] == step)]
                shares = cell.pivot(index="from", columns="to", values="share").reindex(index=NAMES, columns=NAMES)
                ax = axes[r, j]
                image = ax.imshow(shares.values, cmap="Blues", vmin=0, vmax=1)
                for a in range(TRAJECTORY_K):
                    for b in range(TRAJECTORY_K):
                        share = shares.values[a, b]
                        ax.text(
                            b,
                            a,
                            "" if np.isnan(share) else f"{share:.2f}",
                            ha="center",
                            va="center",
                            color=plots.share_text_colour(share),
                        )
                ax.set_xticks(range(TRAJECTORY_K), NAMES)
                ax.set_yticks(range(TRAJECTORY_K), NAMES if j == 0 else [])
                ax.tick_params(length=0)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.set_xlabel(later(step))
                ax.set_title(f"{label}, step {step}")
                if j == 0:
                    ax.set_ylabel(f"{scale}: from state")
                j += 1
        ax = curves[r]
        for method, _, linestyle in methods:
            cell = runs[(runs["Market"] == MARKET) & (runs["Scale"] == scale) & (runs["method"] == method)]
            for s, name in enumerate(NAMES):
                days = cell.loc[cell["state"] == name, "days"].values
                plots.residence_steps(ax, days, s, colours, linestyle)
        ax.set_yscale("log")
        ax.set_xlabel("Residence (trading days)")
        ax.set_title(f"{MARKET_NAMES[MARKET]}, {scale}")
    curves[0].set_ylabel("Share of runs\nat least this long")
    fig.colorbar(image, ax=list(axes[:2].ravel()), label="Row share", shrink=0.6)
    handles = state_legend_handles(NAMES, colours)
    handles += [Line2D([], [], color="black", linestyle=linestyle, label=label) for _, label, linestyle in methods]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    for index, ax in enumerate([axes[0, 0], axes[1, 0]] + curves):
        style.panel_label(ax, index)
    save(fig, path)


BENCHMARK_CAPTION = (
    "\\textbf{The main configuration against the $\\mu$-only mixture, S\\&P~500.} \\textbf{a}, \\textbf{b}, Row "
    f"shares of the transitions between the states of the Gaussian mixture ($k = {TRAJECTORY_K}$) of the 12 features "
    "(Features) and of the Gaussian mixture of $\\mu$ alone ($\\mu$ only) at steps "
    + " and ".join(str(step) for step in TRANSITION_STEPS)
    + ", every pair of epochs, at 1M (\\textbf{a}) and 1Q (\\textbf{b}). \\textbf{c}, \\textbf{d}, Share of the "
    "runs of consecutive epochs in each state that last at least as long as the horizontal axis, features solid and "
    "$\\mu$ only dashed, at 1M (\\textbf{c}) and 1Q (\\textbf{d}); the runs at the ends of the sample are "
    "included. The $\\mu$-only mixture is the one of the VIX check, its states numbered by mean $\\mu$ and sized by "
    "its own fit (Supplementary Tables~\\ref{tab:benchmark-dynamics} and~\\ref{tab:benchmark-conditions})."
)


def supplementary_benchmark_tex(path):
    lines = [
        "% written by figures.py of the analysis repository; do not edit by hand",
        "\\begin{figure}[htbp]",
        "\\centering",
        "\\includegraphics[width=\\textwidth]{supp/benchmark}",
        f"\\caption{{{BENCHMARK_CAPTION}}}",
        "\\label{fig:benchmark}",
        "\\end{figure}",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


# %% Figure 4: the states
def fig_states(path):
    colours = state_colours(TRAJECTORY_K)
    fig, axes = figure(WIDTH_2COL, 0.47 * WIDTH_2COL, 1, 2)
    axes = axes[0]
    for ax, scale in zip(axes, SCALES):
        labels = labels_table(MARKET, scale)
        codes = cell_codes(labels, TRAJECTORY_CELL, TRAJECTORY_K)
        U = labels[["u", "v"]].values
        state_points(ax, U, codes, colours, 2, 0.6)
        for s in range(TRAJECTORY_K):
            state_centre(ax, U[codes == s].mean(axis=0), colours[s])
        ax.set_xlabel(X_LABEL)
        ax.set_ylabel(Y_LABEL)
        ax.set_title(f"{MARKET_NAMES[MARKET]}, {scale}")
    fig.legend(handles=state_legend_handles(NAMES, colours), loc="outside lower center", ncol=TRAJECTORY_K)
    label_panels(axes)
    save(fig, path)


# %% Figure 5: the states against time
def state_bands(ax, dates, codes, colours):
    edges = np.append(dates, dates[-1] + (dates[-1] - dates[-2]))
    starts = np.flatnonzero(np.diff(codes, prepend=-1))
    for first, last in zip(starts, list(starts[1:]) + [len(codes)]):
        ax.axvspan(edges[first], edges[last], facecolor=colours[codes[first]], alpha=0.35, linewidth=0, zorder=0)
    return edges


def vix_panel(ax, dates, validation):
    for start, end in crisis_runs(dates, validation["VIX_crisis"].values.astype(bool)):
        ax.axvspan(start, end, facecolor="black", alpha=0.15, linewidth=0, zorder=0)
    ax.plot(dates, validation["VIX_close"], color="black")
    ax.axhline(VIX_CRISIS, color="tab:red", linestyle="--")
    ax.set_ylabel("VIX close")


def fig_timeline(path):
    labels = labels_table(MARKET, "1M")
    validation = pd.read_csv(
        os.path.join(processed_dir(MARKET, "1M"), "validation.csv"), parse_dates=["Date", "End_Date"]
    )
    same_epochs(validation, labels, "validation.csv")
    dates = mdates.date2num(labels["End_Date"])
    colours = state_colours(TRAJECTORY_K)
    codes = cell_codes(labels, TRAJECTORY_CELL, TRAJECTORY_K)

    fig, axes = figure(WIDTH_2COL, 0.5 * WIDTH_2COL, 2, 1, sharex=True)
    axes = axes[:, 0]
    edges = state_bands(axes[0], dates, codes, colours)
    axes[0].plot(dates, labels["mu"], color="black")
    axes[0].set_ylabel(r"Mean correlation $\mu$")
    vix_panel(axes[1], dates, validation)
    axes[1].set_xlim(edges[0], edges[-1])
    axes[1].xaxis_date()
    axes[1].set_xlabel("Epoch end date")
    handles = [Patch(facecolor=colours[s], alpha=0.35, label=NAMES[s]) for s in range(TRAJECTORY_K)]
    handles += [Patch(facecolor="black", alpha=0.15, label=f"VIX close > {VIX_CRISIS}")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    label_panels(axes)
    save(fig, path)


# %% Figure 6: the risk score over the phase space
def score_panel(ax, market, scale, k):
    # rebuilt from the state Gaussians as stages/risk_score.py does, and checked against its scores
    colours = state_colours(k)
    labels = labels_table(market, scale)
    codes = cell_codes(labels, TRAJECTORY_CELL, k)
    U = labels[["u", "v"]].values
    means, covs, shares = state_gaussians(U, codes, k)
    grid_u, grid_v, field = score_field(U, means, covs, shares)
    epochs = pd.read_csv(os.path.join(results_dir(market, scale), f"risk_score_epochs_k{k}.csv"))
    same = np.allclose(phase_score(U, means, covs, shares)[1], epochs["risk score"].values)
    assert same, "the score differs from Part 6"
    # the greys at 60% opacity, mixed beforehand: transparent bands overlap and draw false contour lines
    greys = ListedColormap(1 - 0.6 * (1 - matplotlib.colormaps["Greys"](np.linspace(0, 1, 256))[:, :3]))
    filled = ax.contourf(grid_u, grid_v, field, levels=np.linspace(0, 1, 21), cmap=greys)
    filled.set_edgecolor("face")
    state_points(ax, U, codes, colours, 1)
    for s in range(k):
        state_centre(ax, means[s], colours[s])
    return filled


def fig_risk_score(path):
    colours = state_colours(TRAJECTORY_K)
    fig, axes = figure(WIDTH_2COL, 0.45 * WIDTH_2COL, 1, 2)
    axes = axes[0]
    for ax, scale in zip(axes, SCALES):
        filled = score_panel(ax, MARKET, scale, TRAJECTORY_K)
        ax.set_xlabel(X_LABEL)
        ax.set_ylabel(Y_LABEL)
        ax.set_title(f"{MARKET_NAMES[MARKET]}, {scale}")
    fig.colorbar(filled, ax=axes, label="Phase space risk score", ticks=[0, 0.5, 1], shrink=0.8)
    fig.legend(handles=state_legend_handles(NAMES, colours), loc="outside lower center", ncol=TRAJECTORY_K)
    label_panels(axes)
    save(fig, path)


# %% The risk score against mu, Markowitz risk and the VIX (Supplementary)
def score_measures(market, scale, k=TRAJECTORY_K):
    out = results_dir(market, scale)
    epochs = pd.read_csv(os.path.join(out, f"risk_score_epochs_k{k}.csv"))
    tests = pd.read_csv(os.path.join(out, "risk_score_tests.csv"))
    tests = tests[tests["k"] == k].set_index("measure")
    score = epochs["risk score"].values
    measures = []
    names = [("mu", r"Mean correlation $\mu$"), ("Markowitz_Risk", "Markowitz risk"), ("VIX_close", "VIX close")]
    for column, name in names:
        if column not in epochs:
            continue
        rho = spearmanr(epochs[column], score)[0]
        same = round(rho, 3) == tests.loc[column, "rho risk score"]
        assert same, f"{market} {scale} {column}: rho differs from the tests"
        measures.append((name, epochs[column].values, rho))
    return score, measures


# %% Figure 7: transitions
def cell_transitions(transitions, algorithm, k):
    # checked against the shares Part 4 wrote
    here = transitions[(transitions["algorithm"] == algorithm) & (transitions["k"] == k)]
    if len(here) == 0:
        return [f"S{s + 1}" for s in range(k)], None
    names = list(dict.fromkeys(here["from"]))
    shares = {}
    for step in TRANSITION_STEPS:
        counts = here[here["step"] == step].pivot(index="from", columns="to", values="count")
        counts = counts.reindex(index=names, columns=names).values.astype(float)
        totals = counts.sum(axis=1, keepdims=True)
        shares[step] = np.divide(counts, totals, out=np.full(counts.shape, np.nan), where=totals > 0)
        written = here[here["step"] == step].pivot(index="from", columns="to", values="share")
        written = written.reindex(index=names, columns=names).values.astype(float)
        assert np.allclose(np.round(shares[step], 3), written, equal_nan=True), f"{algorithm}: shares differ"
    return names, shares


def fig_transitions(path):
    steps = [(step, f"Step {step}") for step in TRANSITION_STEPS]
    matrices = []
    for scale in SCALES:
        transitions = pd.read_csv(os.path.join(results_dir(MARKET, scale), "states_transitions.csv"))
        names, shares = cell_transitions(transitions, TRAJECTORY_CELL, TRAJECTORY_K)
        matrices.append((f"{MARKET_NAMES[MARKET]}, {scale}", names, shares))
    plots.transition_heatmaps(matrices, steps, "", path)


# %% Figure 8: residence times
def fig_residence(path):
    colours = state_colours(TRAJECTORY_K)
    fig, axes = figure(WIDTH_2COL, 0.42 * WIDTH_2COL, 1, 2, sharex=True, sharey=True)
    axes = axes[0]
    for ax, scale in zip(axes, SCALES):
        residence = pd.read_csv(os.path.join(results_dir(MARKET, scale), "states_residence.csv"))
        here = residence[(residence["k"] == TRAJECTORY_K) & (residence["algorithm"] == TRAJECTORY_CELL)]
        for s, name in enumerate(NAMES):
            days = here.loc[here["state"] == name, "days"].values
            plots.residence_steps(ax, days, s, colours)
        ax.set_yscale("log")
        ax.set_xlabel("Residence (trading days)")
        ax.set_title(f"{MARKET_NAMES[MARKET]}, {scale}")
    axes[0].set_ylabel("Share of runs at least this long")
    fig.legend(handles=state_legend_handles(NAMES, colours), loc="outside lower center", ncol=TRAJECTORY_K)
    label_panels(axes)
    save(fig, path)


# %% Figure 9: the state shares per condition
def fig_state_shares(path):
    colours = state_colours(TRAJECTORY_K)
    crisis = NAMES[-1]
    fig, axes = figure(WIDTH_2COL, 0.42 * WIDTH_2COL, 1, 2, sharey=True)
    axes = axes[0]
    for ax, scale in zip(axes, SCALES):
        periods = pd.read_csv(os.path.join(results_dir(MARKET, scale), "trajectories_periods.csv"))
        here = periods[(periods["k"] == TRAJECTORY_K) & (periods["algorithm"] == TRAJECTORY_CELL)]
        here = here.set_index("condition").reindex(CONDITIONS)
        # a recovery broken by nested crises is one episode of several runs
        episodes = pd.read_csv(os.path.join(results_dir(MARKET, scale), "trajectories_episodes.csv"))
        episodes = episodes.groupby("condition")["episode"].nunique()
        labels = [
            f"{condition_name(condition)}\n{episodes.get(condition, 0)} episodes\n"
            f"{int(here.loc[condition, 'epochs']) if pd.notna(here.loc[condition, 'epochs']) else 0} epochs"
            for condition in CONDITIONS
        ]
        bottom = np.zeros(len(CONDITIONS))
        for s in range(TRAJECTORY_K):
            values = here[f"share {NAMES[s]}"].fillna(0).values
            ax.bar(labels, values, bottom=bottom, color=colours[s], width=0.6)
            bottom = bottom + values
        interval = [here[f"share {crisis}{bound}"].values for bound in ["", " 2.5%", " 97.5%"]]
        plots.share_intervals(ax, labels, *interval)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Condition")
        ax.set_title(f"{MARKET_NAMES[MARKET]}, {scale}")
    axes[0].set_ylabel("Share of epochs")
    fig.legend(handles=state_legend_handles(NAMES, colours), loc="outside lower center", ncol=TRAJECTORY_K)
    label_panels(axes)
    save(fig, path)


# %% Figure 10: paths through the phase space
def fig_paths(path):
    out = results_dir(MARKET, "1M")
    epochs = pd.read_csv(os.path.join(out, "trajectories_epochs.csv"), parse_dates=["Date", "End_Date"])
    episodes = pd.read_csv(os.path.join(out, "trajectories_episodes.csv"))
    normal = episodes[episodes["condition"] == "normal"].sort_values("epochs").iloc[-1]["episode"]
    colours = state_colours(TRAJECTORY_K)
    fig, axes = figure(WIDTH_2COL, 0.8 * WIDTH_2COL, 2, 2, sharex=True, sharey=True)
    axes = axes.ravel()
    runs = (epochs["episode"] != epochs["episode"].shift()).cumsum()
    for ax, name in zip(axes, PATH_EPISODES + [normal]):
        # a recovery broken by a nested crisis is several runs of one name
        run = epochs[runs == runs[epochs["episode"] == name].iloc[0]]
        row = episodes[episodes["episode"] == name].iloc[0]
        ax.scatter(epochs["u"], epochs["v"], s=1, color="lightgrey", linewidths=0)
        ax.plot(run["u"], run["v"], color="grey", alpha=0.8)
        for s in range(TRAJECTORY_K):
            here = run[run[MAIN] == NAMES[s]]
            if s == TRAJECTORY_K - 1:
                ax.scatter(here["u"], here["v"], s=12, color="0.25", linewidths=0, zorder=2.9)
            ax.scatter(here["u"], here["v"], s=6, color=colours[s], linewidths=0, zorder=3)
        ax.scatter(
            run["u"].iloc[0],
            run["v"].iloc[0],
            marker="o",
            s=30,
            facecolor="none",
            edgecolor="black",
            linewidth=LINE_WIDTH,
            zorder=4,
            path_effects=HALO,
        )
        ax.scatter(
            run["u"].iloc[-1],
            run["v"].iloc[-1],
            marker="s",
            s=30,
            facecolor="none",
            edgecolor="tab:red",
            linewidth=LINE_WIDTH,
            zorder=4,
            path_effects=HALO,
        )
        condition, tag = name.split(" ", 1)
        title = f"Normal {tag.replace('-', '–')}" if condition == "normal" else f"{tag} {condition}"
        ax.set_title(f"{title} ({row['epochs']} epochs)")
    for ax in axes[2:]:
        ax.set_xlabel(X_LABEL)
    for ax in axes[::2]:
        ax.set_ylabel(Y_LABEL)
    handles = state_legend_handles(NAMES, colours)
    for marker, colour, label in [("o", "black", "Start"), ("s", "tab:red", "End")]:
        handles.append(
            matplotlib.lines.Line2D(
                [], [], marker=marker, linestyle="none", markerfacecolor="none", markeredgecolor=colour, label=label
            )
        )
    handles.append(Line2D([], [], color="grey", alpha=0.8, label="Joins successive epochs"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    label_panels(axes)
    save(fig, path)


# %% Figures 11 and 12: the AI subsystem
def subsystem_table(scale):
    return pd.read_csv(
        os.path.join(results_dir(SUBSYSTEM, scale), "subsystem_epochs.csv"), parse_dates=["Date", "End_Date"]
    )


def market_codes(table, market):
    return np.array([NAMES.index(state) for state in table[f"{market} state"]])


def peak_label(crisis):
    # a crisis is named by the events inside it, or by its year; the marker is its peak, before all of them
    first = crisis.split(",")[0]
    return f"{first} decline" if first.isdigit() else first


def fig_subsystem_timeline(path):
    table = subsystem_table("1M")
    crises = market_conditions(*load_index())[2]
    first, last = table["End_Date"].iloc[0], table["End_Date"].iloc[-1]
    events = [(peak_label(row["crisis"]), row["peak"]) for _, row in crises.iterrows() if first <= row["peak"] <= last]
    # the panel of stocks, not the index that dates the peaks
    labels = {SUBSYSTEM: MARKET_NAMES[SUBSYSTEM], SUBSYSTEM_MARKET: f"{MARKET_NAMES[SUBSYSTEM_MARKET]} panel"}
    series = [
        (labels[market], table[f"{market} mu"].values, market_codes(table, market))
        for market in [SUBSYSTEM, SUBSYSTEM_MARKET]
    ]
    plots.subsystem_timeline(table["End_Date"], series, NAMES, events, "", path)


def fig_subsystem_shares(path):
    shares = pd.read_csv(os.path.join(COMPARE_DIR, "subsystem_shares.csv"))
    shares = shares[shares["condition"].isin(CONDITIONS)].sort_values(
        ["Scale", "market"], ascending=[True, False], kind="stable"
    )
    shares["algorithm"] = [
        f"{MARKET_NAMES[market]}, {scale}" for market, scale in zip(shares["market"], shares["Scale"])
    ]
    plots.period_shares(shares, NAMES, "", path, columns=2)


# %% Figure 13: the dot-com and AI baskets
def bubbles_series(scale):
    series = []
    for market in BUBBLE_MARKETS:
        table = pd.read_csv(
            os.path.join(results_dir(market, scale), "trajectories_epochs.csv"), parse_dates=["Date", "End_Date"]
        )
        crises = market_conditions(*load_index())[2]
        first, last = table["End_Date"].iloc[0], table["End_Date"].iloc[-1]
        events = [
            (peak_label(row["crisis"]), row["peak"]) for _, row in crises.iterrows() if first <= row["peak"] <= last
        ]
        series.append(
            (
                MARKET_NAMES[market],
                table["End_Date"],
                table["mu"].values,
                np.array([NAMES.index(state) for state in table[MAIN]]),
                events,
            )
        )
    return series


def fig_bubbles(path):
    plots.era_timeline(bubbles_series("1M"), NAMES, "", path)


# %% Table 1: the state profile
def tab_profile(path):
    profile = pd.read_csv(os.path.join(COMPARE_DIR, "states_profile.csv"))
    columns = [
        ("mean mu", "$\\mu$", 2),
        ("mean Hm", "$H_\\mathrm{m}$", 2),
        ("mean Hgr", "$H_\\mathrm{gr}$", 2),
        ("mean GARCH_Volatility", "\\hd{GARCH\\\\volatility}", 4),
        ("mean Markowitz_Risk", "\\hd{Markowitz\\\\risk}", 4),
        ("mean Index_Returns", "\\hd{Index\\\\return}", 4),
        ("mean VIX_close", "VIX", 1),
    ]
    rows = []
    for scale in SCALES:
        cell = main_rows(profile, scale)
        assert len(cell) == TRAJECTORY_K, f"{scale}: a state is missing from the profile"
        for _, state in cell.iterrows():
            row = {"Scale": scale, "State": state["state"], "Epochs": int(state["epochs"])}
            for column, header, digits in columns:
                row[header] = f"{state[column]:.{digits}f}"
            rows.append(row)
    table_tex(
        pd.DataFrame(rows),
        f"The states of the Gaussian mixture at $k = {TRAJECTORY_K}$, S\\&P~500: epochs per "
        "state and the mean of each measure over them. The VIX is its close on the last trading day of the "
        "epoch.",
        "tab:profile",
        path,
        left=2,
    )


# %% Table 2: F1 of the crisis state
def out_of_sample_rows():
    oos = pd.read_csv(os.path.join(COMPARE_DIR, "oos_validation.csv"))
    return oos[oos["Market"] == MARKET]


def tab_f1(path):
    validation = pd.read_csv(os.path.join(COMPARE_DIR, "states_validation.csv"))
    oos = out_of_sample_rows()
    rows = []
    for scale in SCALES:
        cell = main_rows(validation, scale).set_index("feature set")
        if len(cell) == 0:
            continue
        walk = oos[(oos["Scale"] == scale) & (oos["scheme"] == "walk-forward")].set_index("feature set")
        rows.append(
            {
                "Scale": scale,
                "\\hd{VIX crisis\\\\epochs}": int(cell.loc["main", "VIX_crisis epochs"]),
                "Precision": f"{cell.loc['main', 'precision']:.3f}",
                "Recall": f"{cell.loc['main', 'recall']:.3f}",
                "F1 (features)": f"{cell.loc['main', 'F1']:.3f}",
                "F1 ($\\mu$)": f"{cell.loc['mu', 'F1']:.3f}",
                "\\hd{F1 out of\\\\sample}": f"{walk.loc['main', 'F1']:.3f}",
            }
        )
    table = pd.DataFrame(rows)
    assert len(table) == len(SCALES), "a scale is missing from the F1 results"
    table_tex(
        table,
        f"Precision, recall and F1 of {NAMES[-1]}, the state with the highest mean correlation, against the VIX "
        f"crisis epochs of the S\\&P~500 (VIX close above {VIX_CRISIS} on the epoch's last trading day), with the "
        f"states clustered from the {N_FEATURES} features or from $\\mu$ alone. Out of sample: the states refitted "
        f"on the epochs before each calendar year from {OOS_FIRST_YEAR} on, with the labels of every test year "
        "pooled before one F1 is computed (Supplementary Table~\\ref{S-tab:oos}).",
        "tab:f1",
        path,
    )


# %% Table 3: the risk score against the risk measures
def tab_risk_score(path):
    tests = pd.read_csv(os.path.join(COMPARE_DIR, "risk_score_tests.csv"))
    names = {
        "mu": "$\\mu$",
        "Markowitz_Risk": "Markowitz risk",
        "GARCH_Volatility": "GARCH volatility",
        "VIX_close": "VIX",
    }
    rows = []
    for scale in SCALES:
        for market in [MARKET, SUBSYSTEM]:
            keep = (tests["Scale"] == scale) & (tests["Market"] == market) & (tests["k"] == TRAJECTORY_K)
            cell = tests[keep].set_index("measure")
            row = {"Scale": scale, "Market": tex(MARKET_NAMES[market]), "Epochs": int(cell["epochs"].iloc[0])}
            for measure, header in names.items():
                row[header] = f"{cell.loc[measure, 'rho risk score']:.3f}" if measure in cell.index else ""
            rows.append(row)
    table_tex(
        pd.DataFrame(rows),
        "Spearman's $\\rho$ of the phase space risk score with the mean correlation $\\mu$, "
        "Markowitz risk, GARCH volatility and (S\\&P~500) the VIX close on the epoch's last trading day, "
        f"$k = {TRAJECTORY_K}$.",
        "tab:risk-score",
        path,
        left=2,
    )


# %% Supplementary tables
def tab_s_f1(scale, path):
    validation = pd.read_csv(os.path.join(COMPARE_DIR, "states_validation.csv"))
    validation = validation[(validation["Scale"] == scale) & (validation["Market"] == MARKET)]
    rows = []
    for k in K_VALUES:
        for algorithm in ALGORITHMS:
            cell = validation[(validation["k"] == k) & (validation["algorithm"] == algorithm)].set_index("feature set")
            row = {"$k$": k, "Algorithm": CELL_NAMES[algorithm]}
            # a cell with an empty state has no F1 and is left blank
            if not cell.loc["main", "empty state"]:
                row["Precision"] = f"{cell.loc['main', 'precision']:.3f}"
                row["Recall"] = f"{cell.loc['main', 'recall']:.3f}"
                row["F1 (features)"] = f"{cell.loc['main', 'F1']:.3f}"
                row["F1 ($\\mu$)"] = f"{cell.loc['mu', 'F1']:.3f}"
            rows.append(row)
    table = pd.DataFrame(rows)
    assert len(table) == len(K_VALUES) * len(ALGORITHMS), f"{scale}: a cell is missing"
    table_tex(
        table,
        "Precision, recall and F1 of the state with the highest mean correlation (Sk) against the VIX crisis "
        f"epochs (VIX close above {VIX_CRISIS} on the epoch's last trading day) of the S\\&P~500 at {scale} for "
        "every clustering algorithm and number of states $k$, with the states clustered from the "
        f"{N_FEATURES} features or from $\\mu$ alone.",
        f"tab:f1-all-{scale}",
        path,
        left=2,
    )


def feature_tex(name):
    return {"mu": "$\\mu$", "Hm": "$H_\\mathrm{m}$", "Hgr": "$H_\\mathrm{gr}$"}.get(name, tex(name.replace("_", " ")))


def tab_s_pca(scale, path):
    pca = pd.read_csv(os.path.join(COMPARE_DIR, "states_pca.csv"))
    pca = pca[pca["Scale"] == scale]
    components = list(dict.fromkeys(pca["component"]))
    rows = []
    for market in PAPER_MARKETS:
        table = pca[pca["Market"] == market].set_index("component")
        assert len(table), f"{market} {scale}: no principal components"
        measures = [(f, feature_tex(f)) for f in MAIN_FEATURES]
        measures += [("variance share", "Variance share"), ("r with mu", "$r$ with $\\mu$")]
        for i, (name, label) in enumerate(measures):
            row = {"Market": tex(MARKET_NAMES[market]) if i == 0 else "", "Feature": label}
            for component in components:
                value = f"{table.loc[component, name]:.2f}" if component in table.index else ""
                row[component] = "0.00" if value == "-0.00" else value
            rows.append(row)
    table_tex(
        pd.DataFrame(rows),
        f"Loadings of the principal components at {scale} on the {N_FEATURES} z-scored "
        f"features, with each component's share of the variance and its Pearson correlation $r$ with $\\mu$. The "
        f"components keep {PCA_TEXT} of the variance; the sign of a component is arbitrary.",
        f"tab:pca-{scale}",
        path,
        left=2,
    )


def tab_s_ai_basket(path):
    universe = pd.read_csv(os.path.join(RAW_DIR, f"{SUBSYSTEM}_universe.csv"))
    basket = universe[universe["included"]].copy()
    sp500 = pd.read_csv(os.path.join(RAW_DIR, f"{SUBSYSTEM_MARKET}_universe.csv"))
    shared = set(sp500.loc[sp500["included"], "ticker"])
    basket["group"] = np.where(basket["ticker"].isin(AI_PLATFORMS), "Named platforms", basket["industry"])
    rows = []
    for tier in AI_TIERS:
        here = basket[basket["tier"] == tier]
        for i, (group, stocks) in enumerate(here.groupby("group", sort=True)):
            rows.append(
                {
                    "Tier": tier.capitalize() if i == 0 else "",
                    "Industry": tex(group),
                    "Stocks": len(stocks),
                    "In the S\\&P~500 panel": int(stocks["ticker"].isin(shared).sum()),
                }
            )
    rows.append(
        {
            "Tier": "All",
            "Industry": "",
            "Stocks": len(basket),
            "In the S\\&P~500 panel": int(basket["ticker"].isin(shared).sum()),
        }
    )
    assert len(basket) == AI_N
    table_tex(
        pd.DataFrame(rows),
        f"The AI basket: its {AI_N} stocks by tier and Yahoo industry. The rule takes the US-listed stocks "
        f"and ADRs of Nasdaq's screener listed by {AI_PREFILTER_IPO} with a market cap of at least "
        f"\\${AI_PREFILTER_CAP / 1e9:.0f}~bn on the download day whose present Yahoo industry is in a tier, and "
        f"the named platforms ({', '.join(AI_PLATFORMS)}) whatever their industry, with one share class per "
        f"company and complete prices, and keeps the {AI_N} with the largest mean daily dollar volume in "
        f"{pd.Timestamp(AI_CAP_DATE):%B %Y}, as the dot-com basket does in December 1995. The last column counts "
        "the stocks also in the S\\&P~500 panel.",
        "tab:ai-basket",
        path,
        left=2,
    )


def p_text(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def tab_s_granger(path):
    granger = pd.read_csv(os.path.join(COMPARE_DIR, "risk_score_granger.csv"))
    granger = granger[(granger["Market"] == MARKET) & (granger["k"] == TRAJECTORY_K)]
    rows = []
    for scale in SCALES:
        for lag in range(1, GRANGER_MAX_LAG + 1):
            here = granger[(granger["Scale"] == scale) & (granger["lag"] == lag)].set_index("cause")
            row = {"Scale": scale, "Lag": lag, "Observations": int(here["observations"].iloc[0])}
            row["\\hd{F score\\\\to VIX}"] = f"{here.loc['risk score', 'F']:.2f}"
            row["\\hd{$p$ score\\\\to VIX}"] = p_text(here.loc["risk score", "p"])
            row["\\hd{F VIX\\\\to score}"] = f"{here.loc['VIX_close', 'F']:.2f}"
            row["\\hd{$p$ VIX\\\\to score}"] = p_text(here.loc["VIX_close", "p"])
            rows.append(row)
    table_tex(
        pd.DataFrame(rows),
        "Granger $F$-tests between the phase space risk score of the S\\&P~500 "
        f"($k = {TRAJECTORY_K}$) and the VIX close on the epoch's last trading day, in both directions. Both "
        f"series are taken at every {PATH_STEP}th epoch, so consecutive windows share no trading days, and in "
        "levels; a lag is one such step ("
        + ", ".join(f"{PATH_STEP * shift} trading days at {scale}" for scale, (_, shift) in SCALES.items())
        + "). The score is in-sample.",
        "tab:granger",
        path,
        left=1,
    )


def stacked(top, bottom):
    # the top line on the row's baseline; \\hd aligns on the bottom line, for headers
    return f"\\begin{{tabular}}[t]{{@{{}}r@{{}}}}{top}\\\\{bottom}\\end{{tabular}}"


def tab_s_oos(path):
    oos = out_of_sample_rows()
    rows = []
    for _, cell in oos.iterrows():
        row = {
            "Scale": cell["Scale"],
            "Scheme": cell["scheme"].capitalize(),
            "Features": f"{N_FEATURES}" if cell["feature set"] == "main" else "$\\mu$",
            "Precision": f"{cell['precision']:.3f}",
            "Recall": f"{cell['recall']:.3f}",
            "F1": f"{cell['F1']:.3f}",
            "\\hd{F1 in\\\\sample}": f"{cell['F1 in sample']:.3f}",
            "\\hd{F1 features\\\\$-$ $\\mu$}": "",
        }
        if cell["feature set"] == "main":
            # the interval under the difference, so the column stays narrow
            row["\\hd{F1 features\\\\$-$ $\\mu$}"] = stacked(
                f"{cell['F1 main - mu']:.3f}", f"{{[}}{cell['2.5%']:.3f}, {cell['97.5%']:.3f}{{]}}"
            ).replace("-", "$-$")
        rows.append(row)
    assert len(rows) == 4 * len(SCALES), "a scale, scheme or feature set is missing from the out-of-sample results"
    # the test epochs and their VIX crisis epochs are the same for every scheme and feature set of a scale
    counts = oos.groupby("Scale", sort=False)[["test epochs", "VIX_crisis epochs"]].agg(["min", "max"])
    assert (counts.xs("min", axis=1, level=1) == counts.xs("max", axis=1, level=1)).all().all()
    epochs = " and ".join(
        f"{int(counts.loc[scale, ('test epochs', 'min')])} at {scale} "
        f"({int(counts.loc[scale, ('VIX_crisis epochs', 'min')])} VIX crisis epochs)"
        for scale in counts.index
    )
    table_tex(
        pd.DataFrame(rows),
        f"Out-of-sample precision, recall and F1 of {NAMES[-1]}, the state with the highest mean correlation, "
        f"against the VIX crisis epochs of the S\\&P~500 (VIX close above {VIX_CRISIS} on the epoch's last trading "
        f"day). Walk-forward: for each calendar year from {OOS_FIRST_YEAR} on, the Gaussian "
        "mixture refitted on the epochs that end before the year's first test epoch starts, the scaling, "
        "principal components and GARCH volatility from those epochs only, and the labels of every test year "
        "pooled before the scores are computed. Split: one fit on the epochs that "
        f"end before the first test epoch starts. Features: the states clustered from all {N_FEATURES} "
        f"features or from $\\mu$ alone. Both score the same test epochs: {epochs}. In sample: the fit on "
        "every epoch, scored on the test epochs. The interval is the 95\\% interval of a "
        f"paired circular block bootstrap ({B_F1} resamples, blocks of {BLOCK} epochs).",
        "tab:oos",
        path,
        left=3,
    )


def tab_s_bubbles(path):
    shares = pd.read_csv(os.path.join(COMPARE_DIR, "bubbles_shares.csv"))
    rows = []
    for scale in SCALES:
        for basket in BUBBLE_MARKETS:
            for condition in ["all"] + CONDITIONS:
                cell = shares[
                    (shares["Scale"] == scale) & (shares["basket"] == basket) & (shares["condition"] == condition)
                ].iloc[0]
                row = {
                    "Scale": scale,
                    "Basket": MARKET_NAMES[basket],
                    "Condition": condition_name(condition),
                    "Epochs": int(cell["epochs"]),
                }
                row["Mean $\\mu$"] = "" if cell["epochs"] == 0 else f"{cell['mean mu']:.3f}"
                for state in NAMES:
                    row[state] = "" if cell["epochs"] == 0 else f"{cell[f'share {state}']:.2f}"
                rows.append(row)
    table_tex(
        pd.DataFrame(rows),
        "State shares of the dot-com basket (1996 to 2002) and the AI basket "
        f"(2021 to 2026) by market condition, each basket with its own Gaussian mixture at $k = {TRAJECTORY_K}$. "
        "Conditions are dated on the S\\&P~500 index with hindsight; a run-up is a rise of the index before a "
        "crisis.",
        "tab:bubbles",
        path,
        left=3,
    )


def benchmark_table(name):
    table = pd.read_csv(os.path.join(COMPARE_DIR, name))
    return table[table["Market"].isin(PAPER_MARKETS)]


def benchmark_cell(summary, market, scale, measure, step=None, state=None):
    keep = (summary["Market"] == market) & (summary["Scale"] == scale) & (summary["measure"] == measure)
    keep &= summary["step"].isna() if step is None else summary["step"] == step
    keep &= summary["state"].isna() if state is None else summary["state"] == state
    rows = summary[keep]
    assert len(rows) == 1, f"{market} {scale} {measure} {step} {state}: {len(rows)} rows"
    return rows.iloc[0]


def benchmark_text(row, kind, stack=False):
    # kind: "share" (three decimals), "count" (numerator of denominator), "ratio" (numerator/denominator and share),
    # "epochs" (a whole number) or "days" (one decimal); stack puts the interval under the value
    cells = []
    for method in BENCHMARK_METHODS:
        if kind == "count":
            cells.append(f"{int(row[f'numerator {method}'])} of {int(row[f'denominator {method}'])}")
        elif kind == "ratio":
            cells.append(
                f"{int(row[f'numerator {method}'])}/{int(row[f'denominator {method}'])} ({row[f'value {method}']:.3f})"
            )
        else:
            cells.append(f"{row[f'value {method}']:.{1 if kind == 'days' else 3}f}")
    difference = f"{row['difference']:.{1 if kind == 'days' else 3}f}".replace("-", "$-$")
    if kind == "count":
        difference = f"{int(row[f'numerator {MAIN}'] - row[f'numerator {MU_ONLY}'])}".replace("-", "$-$")
    if kind == "epochs":
        cells = [f"{int(row[f'value {method}'])}" for method in BENCHMARK_METHODS]
        difference = f"{int(row['difference'])}".replace("-", "$-$")
    if np.isfinite(row["2.5%"]):
        interval = f"{{[}}{row['2.5%']:.3f}, {row['97.5%']:.3f}{{]}}".replace("-", "$-$")
        if isinstance(row["note"], str) and row["note"]:
            interval += "$^\\dagger$"
        difference = stacked(difference, interval) if stack else f"{difference} {interval}"
    return cells + [difference]


def tab_s_benchmark_dynamics(path):
    summary = benchmark_table("benchmark_summary.csv")
    rows = []
    for market in PAPER_MARKETS:
        for scale in SCALES:
            measures = [(f"Epochs {state}", ("epochs", None, state), "epochs") for state in NAMES]
            for step in TRANSITION_STEPS:
                measures.append((f"Persistence step {step}", ("persistence", step, None), "share"))
            for step in TRANSITION_STEPS:
                measures.append((f"{NAMES[-1]} stay step {step}", ("stay", step, NAMES[-1]), "share"))
            for step in TRANSITION_STEPS:
                measures.append((f"{NAMES[0]}--{NAMES[-1]} moves step {step}", ("extreme moves", step, None), "count"))
            for state in NAMES:
                measures.append((f"Median days {state}", ("median residence (days)", None, state), "days"))
            for label, (measure, step, state), kind in measures:
                row = benchmark_cell(summary, market, scale, measure, step, state)
                cells = benchmark_text(row, kind)
                rows.append(
                    {
                        "Market": f"{tex(MARKET_NAMES[market])} {scale}",
                        "Measure": label,
                        "\\hd{Gaussian\\\\mixture}": cells[0],
                        "\\hd{$\\mu$-only\\\\mixture}": cells[1],
                        "\\hd{Difference\\\\{[}95\\% interval{]}}": cells[2],
                    }
                )
    table_tex(
        pd.DataFrame(rows),
        "Dynamics of the main configuration (Gaussian mixture of the 12 features, $k = "
        f"{TRAJECTORY_K}$) and of the Gaussian mixture of $\\mu$ alone at the same $k$ (the $\\mu$-only "
        "mixture of the VIX check), each with its states numbered by mean $\\mu$ and sized by its own fit "
        "(Epochs). A descriptive comparator, not a null model. "
        "Persistence: the share of pairs of epochs $(t, t + h)$ in the same state, every pair at step $h$; "
        f"{NAMES[0]}--{NAMES[-1]} moves: pairs between the extremes in either direction. At step 5 the two "
        "windows of a pair share no trading days, but successive pairs overlap and the horizon is longer. "
        "Median days: the median run of consecutive epochs in a state, times the shift in trading days, the "
        "runs at the ends of the sample included. Difference: 12 features minus $\\mu$ alone, with the 95\\% "
        "interval of a paired circular block bootstrap of the pair or epoch contributions "
        f"({B_PERIODS} resamples, blocks of {BLOCK} contributions) that holds both states and the dates fixed "
        "and so leaves out the uncertainty of the fit; $^\\dagger$: uninformative interval (a denominator below "
        f"{BENCHMARK_MIN_COUNT}, fewer than {BENCHMARK_MIN_VALID * 100:.0f}\\% of the resamples defined, or no "
        "width). Exploratory.",
        "tab:benchmark-dynamics",
        path,
        left=2,
    )


def tab_s_benchmark_conditions(path):
    summary = benchmark_table("benchmark_summary.csv")
    sensitivity = benchmark_table("benchmark_sensitivity.csv")
    crisis = NAMES[-1]
    rows = []
    for market in PAPER_MARKETS:
        for scale in SCALES:
            measures = [
                (f"$P$({crisis} $\\mid$ crisis)", f"P({crisis} | crisis)", "ratio"),
                (f"$P$(crisis $\\mid$ {crisis})", f"P(crisis | {crisis})", "ratio"),
                (f"$P$({crisis} $\\mid$ normal)", f"P({crisis} | normal)", "ratio"),
                ("Crisis $-$ normal", f"P({crisis} | crisis) - P({crisis} | normal)", "share"),
                (f"Crises reach {crisis}", f"named crises reaching {crisis}", "episodes"),
                (f"Recoveries reach {NAMES[0]}", f"named recoveries reaching {NAMES[0]}", "episodes"),
                (f"Recoveries end in {NAMES[0]}", f"named recoveries ending in {NAMES[0]}", "episodes"),
            ]
            for label, measure, kind in measures:
                row = benchmark_cell(summary, market, scale, measure)
                if kind == "episodes":
                    cells = [
                        f"{int(row[f'numerator {method}'])} of {int(row[f'denominator {method}'])}"
                        for method in BENCHMARK_METHODS
                    ]
                    cells.append(f"{int(row[f'numerator {MAIN}'] - row[f'numerator {MU_ONLY}'])}".replace("-", "$-$"))
                else:
                    cells = benchmark_text(row, kind, stack=True)
                rows.append(
                    {
                        "Market": f"{tex(MARKET_NAMES[market])} {scale}",
                        "Measure": label,
                        "\\hd{Gaussian\\\\mixture}": cells[0],
                        "\\hd{$\\mu$-only\\\\mixture}": cells[1],
                        "\\hd{Difference\\\\{[}95\\% interval{]}}": cells[2],
                    }
                )
            left = sensitivity[(sensitivity["Market"] == market) & (sensitivity["Scale"] == scale)]
            if market == MARKET and len(left):
                cells = [
                    f"{left[f'P({crisis} | crisis) {method}'].min():.3f} to "
                    f"{left[f'P({crisis} | crisis) {method}'].max():.3f}"
                    for method in BENCHMARK_METHODS
                ]
                cells.append(f"{left['difference'].min():.3f} to {left['difference'].max():.3f}".replace("-", "$-$"))
                rows.append(
                    {
                        "Market": f"{tex(MARKET_NAMES[market])} {scale}",
                        "Measure": "One crisis left out",
                        "\\hd{Gaussian\\\\mixture}": cells[0],
                        "\\hd{$\\mu$-only\\\\mixture}": cells[1],
                        "\\hd{Difference\\\\{[}95\\% interval{]}}": cells[2],
                    }
                )
    table_tex(
        pd.DataFrame(rows),
        "Market conditions of the main configuration (Gaussian mixture, $k = "
        f"{TRAJECTORY_K}$) and of the $\\mu$-only mixture (Supplementary "
        "Table~\\ref{tab:benchmark-dynamics}), "
        "with numerators and denominators. The conditions are dated with hindsight on the S\\&P~500 index, "
        "the same epochs for both. $P$(" + crisis + " $\\mid$ crisis) is the share of the crisis epochs in "
        f"{crisis}; $P$(crisis $\\mid$ {crisis}) the share of the {crisis} epochs in a crisis. A named crisis "
        f"reaches {crisis} when any of its epochs is in it; a named recovery ends in the state of the last epoch "
        "of its last segment (a recovery broken by nested crises has several). One crisis left out: the range "
        f"over the named crises of $P$({crisis} $\\mid$ crisis) with that crisis's epochs removed from both, the "
        "states not refitted; nested crises are not independent. Interval and $^\\dagger$ as in Supplementary "
        "Table~\\ref{tab:benchmark-dynamics}. Exploratory.",
        "tab:benchmark-conditions",
        path,
        left=2,
    )


SUPPLEMENTARY_TABLES = [
    ("tabS1_f1_1M", lambda path: tab_s_f1("1M", path)),
    ("tabS2_f1_1Q", lambda path: tab_s_f1("1Q", path)),
    ("tabS3_granger", tab_s_granger),
    ("tabS4_oos", tab_s_oos),
    ("tabS5_bubbles", tab_s_bubbles),
    ("tabS6_benchmark_dynamics", tab_s_benchmark_dynamics),
    ("tabS7_benchmark_conditions", tab_s_benchmark_conditions),
    ("tabS8_pca_1M", lambda path: tab_s_pca("1M", path)),
    ("tabS9_pca_1Q", lambda path: tab_s_pca("1Q", path)),
    ("tabS10_ai_basket", tab_s_ai_basket),
]


# %% Supplementary figures
assert K_VALUES == [2, 3, 4], "the captions of states_grid and states_timeline name k = 2, 3 and 4"
# braces doubled for the later str.format
K_PANELS = "(\\textbf{{a}}--\\textbf{{c}}), 3 (\\textbf{{d}}--\\textbf{{f}}) and 4 (\\textbf{{g}}--\\textbf{{i}})"
SUPPLEMENTARY = {}
SUPPLEMENTARY["states_features"] = (
    "\\textbf{{Features over time, {name}.}} Each of the "
    f"{N_FEATURES} features, z-scored over the epochs, against the first trading day of each epoch. Vertical "
    "lines mark single historical events: sell-offs and shocks (red, solid) and index peaks (blue, dashed). They are "
    "not the market conditions, which are intervals dated on the S\\&P~500 index."
)
SUPPLEMENTARY["states_grid"] = (
    "\\textbf{{States at $k = 2$, 3 and 4, {name}.}} Epochs in the phase space coloured by state. K-means (left "
    "column), "
    "a Gaussian mixture (middle column) and a hidden Markov model (HMM, right column) group the principal components "
    f"({PCA_TEXT} of the variance) of {N_FEATURES} z-scored features into $k = 2$ " + K_PANELS + " states. "
    "States are numbered S1 to Sk by mean correlation $\\mu$ and crosses mark the state means."
)
SUPPLEMENTARY["states_timeline"] = (
    "\\textbf{{States over time at $k = 2$, 3 and 4, {name}.}} \\textbf{{a}}--\\textbf{{i}}, Mean correlation $\\mu$ "
    "of "
    "each epoch at its last trading day, with the background coloured by the state of the epoch. The rows show "
    "K-means, "
    "the Gaussian mixture and the HMM with $k = 2$ " + K_PANELS + " states numbered S1 to Sk by mean correlation "
    "$\\mu$. "
    "\\textbf{{j}}, Closing value of the VIX on the last "
    f"trading day of each epoch with the threshold of {VIX_CRISIS} (dashed line). Grey bands mark the VIX crisis "
    "epochs, whose close is above it. The bands do not enter the states."
)
for k in K_VALUES:
    SUPPLEMENTARY[f"states_transitions_k{k}"] = (
        f"\\textbf{{{{Transitions between the states at $k = {k}$, {{name}}.}}}} Row shares of the transitions "
        "from each state (rows) to each state (columns) one epoch later (step 1) and five epochs later "
        "(step 5) for K-means (\\textbf{{a}}), the Gaussian mixture (\\textbf{{b}}) and the HMM (\\textbf{{c}}). "
        "Windows one step "
        "apart share most of their days and windows five steps apart share none."
    )
for k in K_VALUES:
    SUPPLEMENTARY[f"trajectories_shares_k{k}"] = (
        f"\\textbf{{{{State shares by condition at $k = {k}$, {{name}}.}}}} Share of the epochs of normal, "
        "pre-crisis run-up, crisis and recovery conditions in each state for K-means "
        "(\\textbf{{a}}), the Gaussian mixture of the main text (\\textbf{{b}}) "
        f"and the HMM (\\textbf{{{{c}}}}). Error bars are 95\\% intervals of the S{k} "
        f"share from {B_PERIODS} circular block bootstrap resamples with blocks of {BLOCK} epochs. A run-up is a rise "
        "of the index before a crisis, dated with hindsight."
    )
for k in K_VALUES:
    SUPPLEMENTARY[f"states_residence_k{k}"] = (
        f"\\textbf{{{{Residence in the states at $k = {k}$, {{name}}.}}}} Share of the runs of consecutive epochs in "
        "each "
        "state (step 1) that last at least $d$ trading days, for K-means (\\textbf{{a}}), the Gaussian mixture "
        "(\\textbf{{b}}) and the HMM (\\textbf{{c}}). A run of $n$ epochs lasts $n$ times the shift of the scale."
    )
SUPPLEMENTARY["risk_score_map"] = (
    "\\textbf{{The risk score over the phase space at $k = 2$, 3 and 4, {name}.}} Phase space risk score over the "
    "plane "
    "at 1M (\\textbf{{a}}--\\textbf{{c}}) and 1Q (\\textbf{{d}}--\\textbf{{f}}) from the states "
    "of the Gaussian mixture at $k = 2$ (\\textbf{{a}}, \\textbf{{d}}), 3 (\\textbf{{b}}, \\textbf{{e}}) and 4 "
    "(\\textbf{{c}}, \\textbf{{f}}). One Gaussian per state, weighted by the share of epochs in that state, gives the "
    "probability of each state at every position. The score is the expected state with state S$i$ weighted by "
    "$(i - 1)/(k - 1)$, from 0 for S1 to 1 for Sk; it is not a calibrated probability of a crisis. "
    "Points are epochs coloured by state and crosses are the state means.{main_text}"
)
for k in K_VALUES:
    SUPPLEMENTARY[f"risk_score_scatter_k{k}"] = (
        f"\\textbf{{{{The risk score against the mean correlation{{measures}} at $k = {k}$, {{name}}.}}}} Phase space "
        "risk score of each epoch against its mean correlation $\\mu$ (\\textbf{{a}}){join} the risk of its "
        "minimum-variance (Markowitz) portfolio (\\textbf{{b}}){vix}, with Spearman's $\\rho$."
    )
SUPPLEMENTARY["oos_timeline"] = (
    "\\textbf{{States out of sample, {name}.}} \\textbf{{a}}, State of the Gaussian mixture "
    f"($k = {TRAJECTORY_K}$) of each epoch, drawn from its last trading day, fitted on every epoch (in sample), "
    "refitted on the epochs before each "
    f"calendar year from {OOS_FIRST_YEAR} on (walk-forward) and fitted once on the epochs before {OOS_FIRST_YEAR} "
    "(split); out-of-sample rows are blank before the first test epoch. "
    "\\textbf{{b}}, Closing value of the VIX on the last trading day of each epoch with the threshold of "
    f"{VIX_CRISIS} (dashed line). Grey bands mark the VIX crisis epochs, whose close is above it."
)
SUPPLEMENTARY["bubbles_timeline"] = (
    "\\textbf{{The dot-com and AI baskets at 1Q.}} Mean correlation $\\mu$ of the dot-com basket "
    "(\\textbf{{a}}) and the AI basket (\\textbf{{b}}) at the last trading day of each epoch, with the background "
    "coloured by the state of each basket's own Gaussian mixture; dashed lines mark the peaks of the "
    "S\\&P~500 index before each crisis of the era. As Fig.~\\ref{{M-fig:bubbles}} at 1Q."
)
# the timelines need the VIX; the two baskets are one figure
SUPPLEMENTARY_MARKETS = {
    "states_timeline": VALIDATION_MARKETS,
    "oos_timeline": VALIDATION_MARKETS,
    "bubbles_timeline": BUBBLE_MARKETS[-1:],
}
# None: one figure whose rows are the scales, with no scale in the file name
SUPPLEMENTARY_SCALES = {"risk_score_map": [None], "bubbles_timeline": ["1Q"]}


def supplementary_cells():
    cells = []
    for figure_name in SUPPLEMENTARY:
        for scale in SUPPLEMENTARY_SCALES.get(figure_name, SCALES):
            for market in SUPPLEMENTARY_MARKETS.get(figure_name, PAPER_MARKETS):
                cells.append((figure_name, market, scale))
    return cells


def supplementary_stem(figure_name, market, scale):
    return f"{market}_{figure_name}" if scale is None else f"{market}_{scale}_{figure_name}"


def cell_codes(labels, cell, k):
    # the Supplementary captions assume no cell was skipped for an empty state
    column = labels[f"{cell} k{k}"]
    assert not column.isna().any(), f"{cell} k{k} was skipped: an empty state"
    return np.array([[f"S{s + 1}" for s in range(k)].index(name) for name in column])


def supp_states_grid(market, scale, cells, path):
    labels = labels_table(market, scale)
    U = labels[["u", "v"]].values
    fig, axes = figure(WIDTH_2COL, 0.9 * WIDTH_2COL, len(K_VALUES), len(cells), sharex=True, sharey=True)
    for r, k in enumerate(K_VALUES):
        colours = state_colours(k)
        for c, cell in enumerate(cells):
            ax = axes[r, c]
            codes = cell_codes(labels, cell, k)
            state_points(ax, U, codes, colours, 2, 0.6)
            for s in range(k):
                state_centre(ax, U[codes == s].mean(axis=0), colours[s])
            if r == 0:
                ax.set_title(CELL_NAMES[cell])
            if c == 0:
                ax.set_ylabel(Y_LABEL)
            if r == len(K_VALUES) - 1:
                ax.set_xlabel(X_LABEL)
        axes[r, -1].legend(
            handles=state_legend_handles([f"S{s + 1}" for s in range(k)], colours),
            title=f"$k$ = {k}",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
        )
    label_panels(axes.ravel())
    save(fig, path)


def supp_timeline(market, scale, cells, path):
    labels = labels_table(market, scale)
    validation = pd.read_csv(
        os.path.join(processed_dir(market, scale), "validation.csv"), parse_dates=["Date", "End_Date"]
    )
    same_epochs(validation, labels, "validation.csv")
    dates = mdates.date2num(labels["End_Date"])
    # 162 mm in all, within the 0.85 x text height (165 mm) the Supplementary allows, so it prints at full size
    heights = []
    for r in range(len(K_VALUES)):
        heights += ([3] if r else []) + [13] * len(cells)
    heights += [3, 22]
    fig, axes = figure(
        WIDTH_2COL, (sum(heights) + 14) * MM, len(heights), 1, sharex=True, gridspec_kw={"height_ratios": heights}
    )
    axes = axes[:, 0]
    panels = []
    row = 0
    for r, k in enumerate(K_VALUES):
        colours = state_colours(k)
        if r:
            axes[row].axis("off")
            row += 1
        for c, cell in enumerate(cells):
            ax = axes[row]
            edges = state_bands(ax, dates, cell_codes(labels, cell, k), colours)
            ax.plot(dates, labels["mu"], color="black")
            ax.set_ylabel(CELL_NAMES[cell].replace(" ", "\n") + "\n" + r"$\mu$", rotation=0, ha="right", va="center")
            ax.tick_params(axis="x", labelbottom=False)
            if c == 1:
                ax.legend(
                    handles=[Patch(facecolor=colours[s], alpha=0.35, label=f"S{s + 1}") for s in range(k)],
                    title=f"$k$ = {k}",
                    loc="center left",
                    bbox_to_anchor=(1.01, 0.5),
                )
            panels.append(ax)
            row += 1
    axes[row].axis("off")
    ax_vix = axes[row + 1]
    vix_panel(ax_vix, dates, validation)
    ax_vix.legend(
        handles=[Patch(facecolor="black", alpha=0.15, label=f"VIX close > {VIX_CRISIS}")],
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
    )
    ax_vix.set_xlim(edges[0], edges[-1])
    ax_vix.xaxis_date()
    ax_vix.set_xlabel("Epoch end date")
    label_panels(panels + [ax_vix])
    ax_vix.texts[-1].set_y(1.08)  # clear of the top tick label
    save(fig, path)


def supp_risk_score_maps(market, path):
    fig, axes = figure(WIDTH_2COL, 0.8 * WIDTH_2COL, len(SCALES), len(K_VALUES), sharex="row", sharey="row")
    for r, scale in enumerate(SCALES):
        for c, k in enumerate(K_VALUES):
            ax = axes[r, c]
            filled = score_panel(ax, market, scale, k)
            ax.set_title(f"{scale}, $k$ = {k}")
            if c == 0:
                ax.set_ylabel(Y_LABEL)
            if r == len(SCALES) - 1:
                ax.set_xlabel(X_LABEL)
                names = [f"S{s + 1}" for s in range(k)]
                # three entries to a row fit a column; matplotlib fills a legend column by column, so the two-row
                # legend is reordered to read S1 S2 / S3 S4
                handles = state_legend_handles(names, state_colours(k))
                if k > 3:
                    handles = handles[0::2] + handles[1::2]
                ax.legend(
                    handles=handles,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.3),
                    ncol=k if k <= 3 else 2,
                    handlelength=1,
                    columnspacing=0.8,
                )
    fig.colorbar(filled, ax=axes, label="Phase space risk score", ticks=[0, 0.5, 1], shrink=0.6)
    label_panels(axes.ravel())
    save(fig, path)


def supplementary_figure(figure_name, market, scale, path):
    out = None if scale is None else results_dir(market, scale)
    cells = ALGORITHMS
    if figure_name == "states_features":
        eigen = eigen_table(market, scale)
        metrics = pd.read_csv(os.path.join(processed_dir(market, scale), "metrics.csv"), parse_dates=["Date"])
        features = feature_space(metrics, eigen)
        # an event outside the market's dates would stretch the date axis
        events = [
            (name, kind, pd.Timestamp(day))
            for name, kind, day in EVENTS
            if features["Date"].iloc[0] <= pd.Timestamp(day) <= features["Date"].iloc[-1]
        ]
        plots.feature_series(features, MAIN_FEATURES, events, "", path)
    elif figure_name == "states_grid":
        supp_states_grid(market, scale, cells, path)
    elif figure_name == "states_timeline":
        supp_timeline(market, scale, cells, path)
    elif figure_name.startswith("states_transitions_k"):
        k = int(figure_name[-1])
        transitions = pd.read_csv(os.path.join(out, "states_transitions.csv"))
        # the full label does not fit a quarter of the text width, so the caption gives the days shared
        steps = [(step, f"Step {step}") for step in TRANSITION_STEPS]
        matrices = []
        for algorithm in cells:
            names, shares = cell_transitions(transitions, algorithm, k)
            title = CELL_NAMES[algorithm]
            matrices.append((title if shares is not None else f"{title} (skipped)", names, shares))
        plots.transition_heatmaps(matrices, steps, "", path)
    elif figure_name.startswith("states_residence_k"):
        k = int(figure_name[-1])
        residence = pd.read_csv(os.path.join(out, "states_residence.csv"))
        plots.residence_survival(
            residence[residence["k"] == k], cells, [f"S{s + 1}" for s in range(k)], "", path, titles=CELL_NAMES
        )
    elif figure_name.startswith("trajectories_shares_k"):
        k = int(figure_name[-1])
        periods = pd.read_csv(os.path.join(out, "trajectories_periods.csv"))
        periods = periods[(periods["k"] == k) & periods["condition"].isin(CONDITIONS)].copy()
        periods["algorithm"] = periods["algorithm"].map(CELL_NAMES)
        plots.period_shares(periods, [f"S{s + 1}" for s in range(k)], "", path)
    elif figure_name == "risk_score_map":
        supp_risk_score_maps(market, path)
    elif figure_name.startswith("risk_score_scatter_k"):
        plots.score_scatter(*score_measures(market, scale, int(figure_name[-1])), "", path)
    elif figure_name == "oos_timeline":
        labels = pd.read_csv(os.path.join(out, "oos_labels.csv"), parse_dates=["Date", "End_Date"])
        validation = pd.read_csv(
            os.path.join(processed_dir(market, scale), "validation.csv"), parse_dates=["Date", "End_Date"]
        )
        same_epochs(validation, labels, "validation.csv")
        strips = []
        for column, label in [("in sample", "In sample"), ("walk-forward", "Walk-forward"), ("split", "Split")]:
            strips.append(
                (
                    label,
                    np.array([NAMES.index(s) if isinstance(s, str) else np.nan for s in labels[column]], dtype=float),
                )
            )
        plots.states_timeline(
            labels["End_Date"],
            strips,
            NAMES,
            (validation["VIX_close"].values, validation["VIX_crisis"].values.astype(bool), VIX_CRISIS),
            "",
            path,
        )
    elif figure_name == "bubbles_timeline":
        plots.era_timeline(bubbles_series(scale), NAMES, "", path)
    else:
        raise ValueError(f"no drawing for {figure_name}")


BIC_CAPTION = (
    "\\textbf{BIC of Gaussian mixtures in the phase space.} Bayesian information criterion (BIC) of "
    "Gaussian mixtures with $k$ full-covariance components fitted to the phase space of each scale, minus "
    "its minimum. "
    + " and ".join(f"{scale} epochs are {M} trading days shifted by {shift}" for scale, (M, shift) in SCALES.items())
    + f". The vertical axis is linear below {BIC_LINEAR} and logarithmic above. Filled markers show the "
    f"smallest $k$ within {K_RULE_BIC} of the minimum (dotted line)."
)


def supplementary_tex(path):
    lines = [
        "% written by figures.py of the analysis repository; do not edit by hand",
        "\\begin{figure}[htbp]",
        "\\centering",
        "\\includegraphics[width=0.68\\textwidth]{supp/bic}",
        f"\\caption{{{BIC_CAPTION}}}",
        "\\label{fig:bic}",
        "\\end{figure}",
        "",
        "\\clearpage",
    ]
    previous = None
    for figure_name, market, scale in supplementary_cells():
        if previous is not None and figure_name != previous:
            lines.append("\\clearpage")
        previous = figure_name
        key = market if scale is None else f"{market}-{scale}"
        name = tex(MARKET_NAMES[market]).replace(" ", "~") + ("" if scale is None else f" {scale}")
        validated = market in VALIDATION_MARKETS
        vix = " and the VIX close on its last trading day (\\textbf{c})" if validated else ""
        measures = ", portfolio risk and the VIX" if validated else " and portfolio risk"
        # the risk score maps at k = 3 (b, e) are Fig. 6 of the main text
        main_text = (
            " Panels \\textbf{b} and \\textbf{e} are Fig.~\\ref{M-fig:risk-score} of the main text."
            if figure_name == "risk_score_map" and market == MARKET
            else ""
        )
        caption = SUPPLEMENTARY[figure_name].format(
            name=name, join="," if validated else " and", vix=vix, measures=measures, main_text=main_text
        )
        lines += [
            "\\begin{figure}[htbp]",
            "\\centering",
            "\\includegraphics[width=\\textwidth,height=0.85\\textheight,keepaspectratio]"
            f"{{supp/{supplementary_stem(figure_name, market, scale)}}}",
            f"\\caption{{{caption}}}",
            f"\\label{{fig:{figure_name}-{key}}}",
            "\\end{figure}",
            "",
        ]
    lines.append("\\clearpage")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


# %%
def main():
    # the captions say what each figure shows
    style.TITLES = False
    # plots looks these up at each call
    plots.U_LABEL, plots.V_LABEL = X_LABEL, Y_LABEL
    os.makedirs(PAPER_DIR, exist_ok=True)
    figures = [
        ("fig1_pipeline", fig_pipeline),
        ("fig2_phase_space", fig_phase_space),
        ("fig3_density", fig_density),
        ("fig4_states", fig_states),
        ("fig5_timeline", fig_timeline),
        ("fig6_risk_score", fig_risk_score),
        ("fig7_transitions", fig_transitions),
        ("fig8_residence", fig_residence),
        ("fig9_state_shares", fig_state_shares),
        ("fig10_paths", fig_paths),
        ("fig11_subsystem_timeline", fig_subsystem_timeline),
        ("fig12_subsystem_shares", fig_subsystem_shares),
        ("fig13_bubbles", fig_bubbles),
    ]
    for name, draw in figures:
        draw(os.path.join(PAPER_DIR, name + ".png"))
        print("wrote", name, flush=True)
    tables = [("tab1_profile", tab_profile), ("tab2_f1", tab_f1), ("tab3_risk_score", tab_risk_score)]
    tables += SUPPLEMENTARY_TABLES
    for name, write in tables:
        write(os.path.join(PAPER_DIR, name + ".tex"))
        print("wrote", name, flush=True)
    os.makedirs(os.path.join(PAPER_DIR, "supp"), exist_ok=True)
    fig_s_bic(os.path.join(PAPER_DIR, "supp", "bic.png"))
    fig_s_benchmark(os.path.join(PAPER_DIR, "supp", "benchmark.png"))
    supplementary_benchmark_tex(os.path.join(PAPER_DIR, "supplementary_benchmark.tex"))
    for figure_name, market, scale in supplementary_cells():
        supplementary_figure(
            figure_name,
            market,
            scale,
            os.path.join(PAPER_DIR, "supp", supplementary_stem(figure_name, market, scale) + ".png"),
        )
    supplementary_tex(os.path.join(PAPER_DIR, "supplementary_figures.tex"))
    print("wrote the supplementary figures", flush=True)
    if not os.path.isdir(OVERLEAF_DIR):
        print("no paper/ folder: nothing copied", flush=True)
        return
    copies = [("figures", [n for n, _ in figures], ".pdf"), ("tables", [n for n, _ in tables], ".tex")]
    for folder, names, extension in copies:
        os.makedirs(os.path.join(OVERLEAF_DIR, folder), exist_ok=True)
        for name in names:
            shutil.copy(os.path.join(PAPER_DIR, name + extension), os.path.join(OVERLEAF_DIR, folder, name + extension))
    shutil.copy(
        os.path.join(PAPER_DIR, "supplementary_figures.tex"), os.path.join(OVERLEAF_DIR, "supplementary_figures.tex")
    )
    os.makedirs(os.path.join(OVERLEAF_DIR, "figures", "supp"), exist_ok=True)
    for name in ["bic.pdf", "benchmark.pdf"]:
        shutil.copy(os.path.join(PAPER_DIR, "supp", name), os.path.join(OVERLEAF_DIR, "figures", "supp", name))
    shutil.copy(
        os.path.join(PAPER_DIR, "supplementary_benchmark.tex"),
        os.path.join(OVERLEAF_DIR, "supplementary_benchmark.tex"),
    )
    for figure_name, market, scale in supplementary_cells():
        name = supplementary_stem(figure_name, market, scale) + ".pdf"
        shutil.copy(os.path.join(PAPER_DIR, "supp", name), os.path.join(OVERLEAF_DIR, "figures", "supp", name))
    print("copied to", OVERLEAF_DIR, flush=True)


if __name__ == "__main__":
    main()
