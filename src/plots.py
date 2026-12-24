"""The figures of the stages, in the format of src/style.py; saved, never shown."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config import ALGORITHMS
from src.style import (
    FONT_SIZE,
    LINE_WIDTH,
    MAX_HEIGHT,
    MM,
    U_LABEL,
    V_LABEL,
    WIDTH_1COL,
    WIDTH_2COL,
    figure,
    label_panels,
    panel_label,
    save,
    state_colours,
    suptitle,
)

GRID_COLUMNS = len(ALGORITHMS)
CONDITION_NAMES = {"bubble": "run-up"}  # shown for the internal key: a price criterion dated with hindsight
HALO = [patheffects.withStroke(linewidth=3 * LINE_WIDTH, foreground="white")]


def condition_name(condition):
    return CONDITION_NAMES.get(condition, condition).capitalize()


def feature_series(metrics, features, events, title, path):
    fig, axes = figure(WIDTH_2COL, 13 * MM * len(features), len(features), 1, sharex=True)
    axes = axes[:, 0]
    for ax, feature in zip(axes, features):
        values = metrics[feature]
        ax.plot(metrics["Date"], (values - values.mean()) / values.std(ddof=0), color="black")
        for _, kind, date in events:
            crisis = kind == "crisis"
            ax.axvline(date, color="red" if crisis else "blue", linestyle="-" if crisis else "--", alpha=0.5)
        symbols = {"mu": r"$\mu$", "Hm": r"$H_\mathrm{m}$", "Hgr": r"$H_\mathrm{gr}$"}
        label = symbols.get(feature, feature.replace("_", " "))
        ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=10)
    axes[0].plot([], [], color="red", label="Sell-off or shock (event date)")
    axes[0].plot([], [], color="blue", linestyle="--", label="Index peak (event date)")
    axes[-1].set_xlabel("Epoch start date")
    fig.legend(loc="outside lower center", ncol=2)
    suptitle(fig, f"{title}: features (z-scored) by epoch start date")
    save(fig, path)


def panel_grid(n, panel_height, columns=GRID_COLUMNS, **kwargs):
    rows = int(np.ceil(n / columns))
    fig, axes = figure(WIDTH_2COL, panel_height * rows, rows, columns, **kwargs)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


def phase_labels(axes, n, columns):
    for i, ax in enumerate(axes[:n]):
        if i % columns == 0:
            ax.set_ylabel(V_LABEL)
        if i + columns >= n:
            ax.set_xlabel(U_LABEL)


def skipped_panel(ax, title):
    ax.text(0.5, 0.5, "Skipped:\na state has no epochs", ha="center", va="center", transform=ax.transAxes, color="grey")
    ax.set_title(title)


def residence_curve(days):
    durations, counts = np.unique(days, return_counts=True)
    if not len(counts):
        return durations, np.array([], dtype=float)
    survival = np.cumsum(counts[::-1])[::-1] / counts.sum()
    # Start at zero so even a single observed duration has a visible plateau.
    return np.r_[0, durations], np.r_[1.0, survival]


def residence_steps(ax, days, s, colours, linestyle="-"):
    # the highest state is too light for a white page, so its line has a dark edge and lies under the others
    light = s == len(colours) - 1
    edge = [patheffects.withStroke(linewidth=2 * LINE_WIDTH, foreground="black")] if light else None
    ax.step(
        *residence_curve(days),
        where="pre",
        color=colours[s],
        linestyle=linestyle,
        path_effects=edge,
        zorder=1.9 if light else 2,
    )


def residence_survival(residence, cells, names, title, path, titles=None):
    colours = state_colours(len(names))
    fig, axes = panel_grid(len(cells), 0.3 * WIDTH_2COL, sharex=True, sharey=True)
    for ax, cell in zip(axes, cells):
        here = residence[residence["algorithm"] == cell]
        panel_title = cell if titles is None else titles[cell]
        if len(here) == 0:
            skipped_panel(ax, panel_title)
            continue
        for s, name in enumerate(names):
            days = here.loc[here["state"] == name, "days"].values
            if len(days) == 0:
                continue
            residence_steps(ax, days, s, colours)
        ax.set_yscale("log")
        ax.set_title(panel_title)
        ax.set_xlabel("Residence (trading days)")
    for ax in axes[::GRID_COLUMNS]:
        ax.set_ylabel("Share of runs\nat least this long")
    label_panels(axes[: len(cells)])
    fig.legend(handles=state_legend_handles(names, colours), loc="outside lower center", ncol=len(names))
    suptitle(fig, f"{title}: residence times in each state (step 1)")
    save(fig, path)


def share_text_colour(share):
    # white and black text have equal contrast on the Blues map at about 0.72
    return "white" if share > 0.72 else "black"


def later(step):
    return f"To, {step} epoch{'s' if step > 1 else ''} later"


def transition_heatmaps(matrices, steps, title, path):
    # matrices: (name, state names, {step: shares} or None); steps: (step, panel title)
    n_steps = len(steps)
    per_row = 2
    rows = int(np.ceil(len(matrices) / per_row))
    height = 0.29 * WIDTH_2COL * rows
    assert height <= MAX_HEIGHT, f"a figure is at most {MAX_HEIGHT / MM:.0f} mm tall"
    fig = plt.figure(figsize=(WIDTH_2COL, height))
    # a subfigure per cell, so its title spans its panels
    grid, side = fig.subfigures(1, 2, width_ratios=[1, 0.12])
    cells = grid.subfigures(rows, per_row, squeeze=False)
    im = None
    for m, (name, names, shares) in enumerate(matrices):
        cell = cells[m // per_row, m % per_row]
        cell.suptitle(name)
        axes = cell.subplots(1, n_steps)
        cell.text(
            0.01, 0.99, "abcdefghijklmnopqrstuvwxyz"[m], ha="left", va="top", fontweight="bold", fontsize=FONT_SIZE
        )
        for j, (step, label) in enumerate(steps):
            ax = axes[j]
            if shares is None:
                skipped_panel(ax, label)
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            im = ax.imshow(shares[step], cmap="Blues", vmin=0, vmax=1)
            for a in range(len(names)):
                for b in range(len(names)):
                    share = shares[step][a, b]
                    text = "" if np.isnan(share) else f"{share:.2f}"
                    ax.text(
                        b,
                        a,
                        text,
                        ha="center",
                        va="center",
                        color=share_text_colour(share),
                        fontsize=FONT_SIZE - 1 if len(names) > 3 else FONT_SIZE,
                    )
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names)
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names if j == 0 else [])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xlabel(later(step))
            if j == 0:
                ax.set_ylabel("From state")
            ax.set_title(label)
    suptitle(fig, f"{title}: counted transitions (row shares), the steps side by side")
    if im is not None:
        side.colorbar(im, cax=side.add_axes([0.05, 0.25, 0.18, 0.5]), label="Row share")
    save(fig, path)


def states_grid(U, cells, names, title, path):
    # cells: (labels or None, title)
    colours = state_colours(len(names))
    fig, axes = panel_grid(len(cells), 0.317 * WIDTH_2COL, sharex=True, sharey=True)
    for ax, (labels, panel_title) in zip(axes, cells):
        if labels is None:
            skipped_panel(ax, panel_title)
            continue
        for s in range(len(names)):
            ax.scatter(
                U[labels == s, 0], U[labels == s, 1], color=colours[s], s=2, alpha=0.5, linewidths=0, label=names[s]
            )
        for s in range(len(names)):
            ax.scatter(
                U[labels == s, 0].mean(),
                U[labels == s, 1].mean(),
                marker="X",
                s=50,
                color=colours[s],
                edgecolor="black",
                linewidth=LINE_WIDTH,
            )
        ax.set_title(panel_title)
    phase_labels(axes, len(cells), GRID_COLUMNS)
    label_panels(axes[: len(cells)])
    fig.legend(handles=state_legend_handles(names, colours), loc="outside lower center", ncol=len(names))
    suptitle(
        fig,
        f"{title}, k = {len(names)}: feature-space states in the phase space (X = centroid), one panel per algorithm",
    )
    save(fig, path)


def state_legend_handles(names, colours):
    return [Patch(facecolor=colours[s], label=names[s]) for s in range(len(names))]


def crisis_runs(dates, crisis):
    # an epoch spans up to the next epoch's date
    edges = list(dates) + [dates[-1] + (dates[-1] - dates[-2])]
    runs = []
    start = None
    for i in range(len(crisis)):
        if crisis[i] and start is None:
            start = i
        if start is not None and (i == len(crisis) - 1 or not crisis[i + 1]):
            runs.append((edges[start], edges[i + 1]))
            start = None
    return runs


def states_timeline(dates, cells, names, validation, title, path):
    # cells: (row label, labels or None); validation: (VIX_close, VIX_crisis, VIX_CRISIS) or None for strips only
    dates = pd.DatetimeIndex(dates)
    assert dates.is_unique and dates.is_monotonic_increasing, "timeline dates not unique and in time order"
    assert all(labels is None or len(labels) == len(dates) for _, labels in cells), "a strip differs in length"
    assert validation is None or len(validation[0]) == len(validation[1]) == len(dates), "the VIX differs in length"
    colours = state_colours(len(names))
    dates = np.array(mdates.date2num(dates))
    edges = np.append(dates, dates[-1] + (dates[-1] - dates[-2]))
    runs = crisis_runs(dates, validation[1]) if validation is not None else []
    heights = [4] * len(cells)
    if validation is not None:
        heights += [3, 30]
    fig, axes = figure(
        WIDTH_2COL, (sum(heights) + 22) * MM, len(heights), 1, sharex=True, gridspec_kw={"height_ratios": heights}
    )
    axes = axes[:, 0]
    strips = list(axes[: len(cells)])
    for ax, (label, labels) in zip(strips, cells):
        if labels is None:
            ax.set_ylabel(f"{label} (skipped)", rotation=0, ha="right", va="center", color="grey")
        else:
            ax.pcolormesh(
                edges, [0, 1], labels[None, :], cmap=ListedColormap(colours), vmin=-0.5, vmax=len(colours) - 0.5
            )
            ax.set_ylabel(label, rotation=0, ha="right", va="center")
    row = len(cells)
    for ax in strips:
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)
    if validation is not None:
        panel_label(strips[0], 0)

    bottom = strips[-1]
    handles = state_legend_handles(names, colours)
    if validation is not None:
        vix_close, crisis, vix_line = validation
        axes[row].axis("off")
        ax_vix = axes[row + 1]
        ax_vix.plot(dates, vix_close, color="black")
        ax_vix.axhline(vix_line, color="tab:red", linestyle="--")
        ax_vix.set_ylabel("VIX close\n(epoch end)")
        for start, end in runs:
            ax_vix.axvspan(start, end, facecolor="black", alpha=0.15, linewidth=0)
        panel_label(ax_vix, 1)
        bottom = ax_vix
        handles += [
            Patch(facecolor="black", alpha=0.15, label=f"VIX close > {vix_line}"),
            Line2D([], [], color="tab:red", linestyle="--", label=f"VIX = {vix_line}"),
        ]
    bottom.xaxis_date()
    bottom.set_xlabel("Epoch end date")
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    shaded = "; shaded: VIX crisis epochs" if validation is not None else ""
    suptitle(fig, f"{title}, k = {len(names)}: states over time (one strip per cell{shaded})")
    save(fig, path)


def trajectory_paths(U, episodes, names, title, path):
    # episodes: (title, epoch indices, state codes)
    colours = state_colours(len(names))
    columns = 5
    fig, axes = panel_grid(len(episodes), WIDTH_2COL / columns, columns=columns, sharex=True, sharey=True)
    for ax, (panel_title, index, codes) in zip(axes, episodes):
        ax.scatter(U[:, 0], U[:, 1], s=1, color="lightgrey", linewidths=0)
        ax.plot(U[index, 0], U[index, 1], color="grey", alpha=0.8)
        for s in range(len(names)):
            here = index[codes == s]
            ax.scatter(U[here, 0], U[here, 1], s=4, color=colours[s], linewidths=0, label=names[s], zorder=3)
        ax.scatter(
            *U[index[0]],
            marker="o",
            s=25,
            facecolor="none",
            edgecolor="black",
            linewidth=LINE_WIDTH,
            zorder=4,
            label="Start",
        )
        ax.scatter(
            *U[index[-1]],
            marker="s",
            s=25,
            facecolor="none",
            edgecolor="red",
            linewidth=LINE_WIDTH,
            zorder=4,
            label="End",
        )
        ax.set_title(panel_title)
    phase_labels(axes, len(episodes), columns)
    label_panels(axes[: len(episodes)])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels))
    suptitle(fig, f"{title}: paths through the phase space per episode, coloured by state")
    save(fig, path)


def timeline_legend(fig, names, colours):
    handles = [Patch(facecolor=colours[s], alpha=0.35, label=names[s]) for s in range(len(names))]
    handles += [Line2D([], [], color="tab:red", linestyle="--", label="Peak of the S&P 500 index before a crisis")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))


def subsystem_timeline(dates, series, names, events, title, path):
    # series: (market, mu, state codes)
    colours = state_colours(len(names))
    fig, axes = figure(WIDTH_2COL, 0.25 * WIDTH_2COL * len(series), len(series), 1, sharex=True, sharey=True)
    axes = axes[:, 0]
    dates = mdates.date2num(pd.DatetimeIndex(dates))
    edges = np.append(dates, dates[-1] + (dates[-1] - dates[-2]))
    for ax, (market, mu, codes) in zip(axes, series):
        starts = np.flatnonzero(np.diff(codes, prepend=-1))
        for first, last in zip(starts, list(starts[1:]) + [len(codes)]):
            ax.axvspan(edges[first], edges[last], facecolor=colours[codes[first]], alpha=0.35, linewidth=0, zorder=0)
        ax.plot(dates, mu, color="black")
        for name, day in events:
            ax.axvline(mdates.date2num(day), color="tab:red", linestyle="--")
        ax.set_ylabel(f"{market}\nmean correlation $\\mu$")
    for name, day in events:
        axes[0].text(
            mdates.date2num(day), 1.02, name, transform=axes[0].get_xaxis_transform(), ha="center", va="bottom"
        )
    axes[-1].set_xlim(edges[0], edges[-1])
    axes[-1].xaxis_date()
    axes[-1].set_xlabel("Epoch end date")
    label_panels(axes)
    timeline_legend(fig, names, colours)
    suptitle(fig, f"{title}: mean correlation over the states of each market")
    save(fig, path)


def era_timeline(series, names, title, path):
    # series: (label, epoch end dates, mu, state codes, events as (name, day))
    colours = state_colours(len(names))
    fig, axes = figure(WIDTH_2COL, 0.25 * WIDTH_2COL * len(series), len(series), 1, sharey=True)
    axes = axes[:, 0]
    for ax, (label, dates, mu, codes, events) in zip(axes, series):
        dates = mdates.date2num(pd.DatetimeIndex(dates))
        edges = np.append(dates, dates[-1] + (dates[-1] - dates[-2]))
        starts = np.flatnonzero(np.diff(codes, prepend=-1))
        for first, last in zip(starts, list(starts[1:]) + [len(codes)]):
            ax.axvspan(edges[first], edges[last], facecolor=colours[codes[first]], alpha=0.35, linewidth=0, zorder=0)
        ax.plot(dates, mu, color="black")
        for name, day in events:
            ax.axvline(mdates.date2num(day), color="tab:red", linestyle="--")
            ax.text(mdates.date2num(day), 1.02, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom")
        ax.set_xlim(edges[0], edges[-1])
        ax.xaxis_date()
        ax.set_ylabel(f"{label}\nmean correlation $\\mu$")
    axes[-1].set_xlabel("Epoch end date")
    label_panels(axes)
    timeline_legend(fig, names, colours)
    suptitle(fig, f"{title}: mean correlation over the states of each era")
    save(fig, path)


def share_intervals(ax, labels, share, low, high):
    # the top state's share hangs from 1; a light edge shows the bars on the darkest state
    _, caps, bars = ax.errorbar(
        labels, 1 - share, yerr=[high - share, share - low], fmt="none", ecolor="black", capsize=2
    )
    for artist in list(caps) + list(bars):
        artist.set_clip_on(False)
        artist.set_path_effects([patheffects.withStroke(linewidth=2 * LINE_WIDTH, foreground="white")])


def period_shares(shares, names, title, path, columns=GRID_COLUMNS):
    colours = state_colours(len(names))
    cells = list(dict.fromkeys(shares["algorithm"]))
    fig, axes = panel_grid(len(cells), 0.246 * WIDTH_2COL, columns, sharey=True)
    for ax, cell in zip(axes, cells):
        here = shares[shares["algorithm"] == cell]
        labels = [condition_name(condition) for condition in here["condition"]]
        bottom = np.zeros(len(here))
        for s in range(len(names)):
            values = here[f"share {names[s]}"].fillna(0).values
            ax.bar(labels, values, bottom=bottom, color=colours[s], width=0.6, label=names[s])
            bottom = bottom + values
        crisis = names[-1]
        if f"share {crisis} 2.5%" in here:
            interval = [here[f"share {crisis}{bound}"].values for bound in ["", " 2.5%", " 97.5%"]]
            share_intervals(ax, labels, *interval)
        ax.set_title(cell)
        ax.set_xlabel("Condition")
        ax.set_ylim(0, 1)
    for ax in axes[::columns]:
        ax.set_ylabel("Share of epochs")
    label_panels(axes[: len(cells)])
    for ax in axes[: len(cells)]:
        ax.texts[-1].set_y(1.08)  # clear of the top tick label
    fig.legend(handles=state_legend_handles(names, colours), loc="outside lower center", ncol=len(names))
    suptitle(fig, f"{title}: share of epochs in each state, by condition (bars: 95% interval of the {names[-1]} share)")
    save(fig, path)


def score_map(U, codes, means, grid_u, grid_v, field, names, title, path):
    colours = state_colours(len(names))
    fig, axes = figure(WIDTH_1COL, 80 * MM)
    ax = axes[0, 0]
    filled = ax.contourf(grid_u, grid_v, field, levels=np.linspace(0, 1, 21), cmap="Greys", alpha=0.6)
    fig.colorbar(filled, ax=ax, label="Phase space risk score")
    for s in range(len(names)):
        ax.scatter(U[codes == s, 0], U[codes == s, 1], s=2, color=colours[s], linewidths=0, label=names[s])
        ax.scatter(*means[s], marker="X", s=50, color=colours[s], edgecolor="black", linewidth=LINE_WIDTH, zorder=4)
    ax.set_xlabel(U_LABEL)
    ax.set_ylabel(V_LABEL)
    ax.legend(loc="lower left", markerscale=3)
    suptitle(fig, f"{title}:\nphase space risk score (X = state centres)")
    save(fig, path)


def score_scatter(score, measures, title, path):
    # measures: (axis label, values, Spearman rho)
    fig, axes = figure(WIDTH_2COL, 0.36 * WIDTH_2COL, 1, len(measures), sharey=True)
    axes = axes[0]
    for ax, (name, values, rho) in zip(axes, measures):
        ax.scatter(values, score, s=2, color="grey", alpha=0.6, linewidths=0)
        ax.set_title(f"Spearman $\\rho$ = {rho:.2f}")
        ax.set_xlabel(name)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("Phase space risk score")
    label_panels(axes)
    suptitle(fig, f"{title}: risk score against each measure")
    save(fig, path)
