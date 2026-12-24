"""The dot-com basket against the AI basket, each with its own states; fits nothing."""

# %%
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import BUBBLE_MARKETS, COMPARE_DIR, SCALES, TRAJECTORY_CELL, TRAJECTORY_K, processed_dir, results_dir
from src import plots
from src.data import check_cache_params, load_index
from src.stats import condition_groups, condition_row, market_conditions, same_epochs

NAMES = [f"S{s + 1}" for s in range(TRAJECTORY_K)]
COLUMN = f"{TRAJECTORY_CELL} k{TRAJECTORY_K}"
COMPARE_TABLES = ["bubbles_shares.csv", "bubbles_summary.csv"]


def _epochs(market, scale):
    path = os.path.join(results_dir(market, scale), "trajectories_epochs.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: run the trajectories stage first")
    return pd.read_csv(path, parse_dates=["Date", "End_Date"])


def _residence(market, scale):
    table = pd.read_csv(os.path.join(results_dir(market, scale), "states_residence.csv"))
    table = table[(table["k"] == TRAJECTORY_K) & (table["algorithm"] == TRAJECTORY_CELL)]
    rows = []
    for state in NAMES:
        days = table.loc[table["state"] == state, "days"]
        rows.append(
            {
                "basket": market,
                "state": state,
                "runs": len(days),
                "mean days": days.mean(),
                "median days": days.median(),
                "longest days": days.max(),
            }
        )
    return rows


def _update_compare():
    for name in COMPARE_TABLES:
        tables = []
        for scale in SCALES:
            path = os.path.join(results_dir(BUBBLE_MARKETS[-1], scale), name)
            if os.path.exists(path):
                table = pd.read_csv(path)
                table.insert(0, "Scale", scale)
                tables.append(table)
        if tables:
            os.makedirs(COMPARE_DIR, exist_ok=True)
            pd.concat(tables, ignore_index=True).to_csv(os.path.join(COMPARE_DIR, name), index=False)


def run(market, scale):
    if market != BUBBLE_MARKETS[-1]:
        print(f"bubbles: nothing to do for {market}", flush=True)
        return
    M, shift = SCALES[scale]
    out = results_dir(market, scale)
    for name in BUBBLE_MARKETS:
        check_cache_params(name, scale)
    epochs = {name: _epochs(name, scale) for name in BUBBLE_MARKETS}
    # checked before anything is written
    for name in BUBBLE_MARKETS:
        eigen = pd.read_csv(os.path.join(processed_dir(name, scale), "eigen.csv"), parse_dates=["Date", "End_Date"])
        labels = pd.read_csv(
            os.path.join(results_dir(name, scale), "states_labels.csv"), parse_dates=["Date", "End_Date"]
        )
        same_epochs(eigen, epochs[name], f"{name} eigen.csv")
        same_epochs(labels, epochs[name], f"{name} states_labels.csv")
        assert np.allclose(epochs[name]["mu"].values, eigen["mu"].values, rtol=0, atol=1e-12), f"{name}: mu differs"
        assert epochs[name][COLUMN].equals(labels[COLUMN]), f"{name}: Part 5 holds other states than Part 4"
        assert epochs[name][COLUMN].isin(NAMES).all(), f"{name}: the main cell was skipped or has unknown states"

    shares = []
    residence = []
    for name in BUBBLE_MARKETS:
        for condition, runs in condition_groups(epochs[name]):
            row = {"basket": name, "condition": condition}
            row.update(condition_row(runs, "mu", COLUMN, NAMES))
            shares.append(row)
        residence += _residence(name, scale)
    pd.DataFrame(shares).round(3).to_csv(os.path.join(out, "bubbles_shares.csv"), index=False)
    pd.DataFrame(residence).round(1).to_csv(os.path.join(out, "bubbles_residence.csv"), index=False)

    summary = []
    for name in BUBBLE_MARKETS:
        ends = epochs[name]["End_Date"]
        summary.append(
            {
                "basket": name,
                "epochs": len(epochs[name]),
                "first epoch end": ends.iloc[0].date(),
                "last epoch end": ends.iloc[-1].date(),
            }
        )
    pd.DataFrame(summary).to_csv(os.path.join(out, "bubbles_summary.csv"), index=False)

    series = []
    for name in BUBBLE_MARKETS:
        table = epochs[name]
        crises = market_conditions(*load_index())[2]
        first, last = table["End_Date"].iloc[0], table["End_Date"].iloc[-1]
        events = [(row["crisis"], row["peak"]) for _, row in crises.iterrows() if first <= row["peak"] <= last]
        series.append(
            (name, table["End_Date"], table["mu"].values, np.array([NAMES.index(s) for s in table[COLUMN]]), events)
        )
    title = f"Dot-com and AI baskets {scale} ({M}/{shift}), {TRAJECTORY_CELL} k = {TRAJECTORY_K}"
    plots.era_timeline(series, NAMES, title, os.path.join(out, "bubbles_timeline.png"))
    _update_compare()
