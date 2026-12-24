"""Section 7: the AI basket against the S&P 500 on their shared epochs; fits nothing."""

# %%
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import (
    COMPARE_DIR,
    CONDITIONS,
    SCALES,
    SUBSYSTEM,
    SUBSYSTEM_MARKET,
    TRAJECTORY_CELL,
    TRAJECTORY_K,
    results_dir,
)
from src import plots
from src.data import check_cache_params, load_index
from src.stats import condition_groups, condition_row, epoch_conditions, market_conditions

NAMES = [f"S{s + 1}" for s in range(TRAJECTORY_K)]
COLUMN = f"{TRAJECTORY_CELL} k{TRAJECTORY_K}"


def _labels(market, scale):
    path = os.path.join(results_dir(market, scale), "states_labels.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: run the states stage first")
    return pd.read_csv(path, parse_dates=["Date", "End_Date"])


def _shared(scale):
    sub = _labels(SUBSYSTEM, scale)
    market = _labels(SUBSYSTEM_MARKET, scale)
    for name, labels in [(SUBSYSTEM, sub), (SUBSYSTEM_MARKET, market)]:
        for column in ["Date", "End_Date"]:
            assert labels[column].is_unique and labels[column].is_monotonic_increasing, f"{name}: {column} not in order"
        assert labels[COLUMN].isin(NAMES).all(), f"{name}: the main cell was skipped or has unknown states"
    market = market.set_index("End_Date")
    assert sub["End_Date"].isin(market.index).all(), "a subsystem epoch is not an epoch of the market"
    market = market.loc[sub["End_Date"]]
    assert (market["Date"].values == sub["Date"].values).all(), "the shared epochs start on different days"
    table = pd.DataFrame()
    table["Date"] = sub["Date"]
    table["End_Date"] = sub["End_Date"]
    conditions = epoch_conditions(sub["Date"], sub["End_Date"])
    table["condition"] = conditions["condition"].values
    table["episode"] = conditions["episode"].values
    for name, labels in [(SUBSYSTEM, sub), (SUBSYSTEM_MARKET, market)]:
        for column in ["mu", "u", "v"]:
            table[f"{name} {column}"] = labels[column].values
        table[f"{name} state"] = labels[COLUMN].values
    return table


def _shares(table):
    rows = []
    for condition, runs in condition_groups(table):
        for name in [SUBSYSTEM, SUBSYSTEM_MARKET]:
            row = {"condition": condition, "market": name}
            row.update(condition_row(runs, f"{name} mu", f"{name} state", NAMES))
            rows.append(row)
    return pd.DataFrame(rows)


def _crosstab(table):
    rows = []
    for condition in ["all"] + CONDITIONS:
        inside = table if condition == "all" else table[table["condition"] == condition]
        for market_state in NAMES:
            for sub_state in NAMES:
                both = (inside[f"{SUBSYSTEM_MARKET} state"] == market_state) & (
                    inside[f"{SUBSYSTEM} state"] == sub_state
                )
                rows.append(
                    {
                        "condition": condition,
                        f"{SUBSYSTEM_MARKET} state": market_state,
                        f"{SUBSYSTEM} state": sub_state,
                        "epochs": int(both.sum()),
                    }
                )
    return pd.DataFrame(rows)


def _update_compare():
    tables = []
    for scale in SCALES:
        path = os.path.join(results_dir(SUBSYSTEM, scale), "subsystem_shares.csv")
        if os.path.exists(path):
            table = pd.read_csv(path)
            table.insert(0, "Scale", scale)
            tables.append(table)
    if tables:
        os.makedirs(COMPARE_DIR, exist_ok=True)
        pd.concat(tables, ignore_index=True).to_csv(os.path.join(COMPARE_DIR, "subsystem_shares.csv"), index=False)


def run(market, scale):
    if market != SUBSYSTEM:
        print(f"subsystem: nothing to do for {market}", flush=True)
        return
    M, shift = SCALES[scale]
    out = results_dir(SUBSYSTEM, scale)
    # the labels are only as current as the caches they were fitted on
    for name in [SUBSYSTEM, SUBSYSTEM_MARKET]:
        check_cache_params(name, scale)
    table = _shared(scale)
    table.to_csv(os.path.join(out, "subsystem_epochs.csv"), index=False, date_format="%Y-%m-%d")
    _shares(table).round(3).to_csv(os.path.join(out, "subsystem_shares.csv"), index=False)
    _crosstab(table).to_csv(os.path.join(out, "subsystem_crosstab.csv"), index=False)

    title = f"{SUBSYSTEM} and {SUBSYSTEM_MARKET} {scale} ({M}/{shift}), {TRAJECTORY_CELL} k = {TRAJECTORY_K}"
    crises = market_conditions(*load_index())[2]
    first, last = table["End_Date"].iloc[0], table["End_Date"].iloc[-1]
    events = [(row["crisis"], row["peak"]) for _, row in crises.iterrows() if first <= row["peak"] <= last]
    series = [
        (name, table[f"{name} mu"].values, np.array([NAMES.index(s) for s in table[f"{name} state"]]))
        for name in [SUBSYSTEM, SUBSYSTEM_MARKET]
    ]
    plots.subsystem_timeline(
        table["End_Date"], series, NAMES, events, title, os.path.join(out, "subsystem_timeline.png")
    )
    print(
        title,
        "| shared epochs:",
        len(table),
        "|",
        ", ".join(f"{c} {n}" for c, n in table["condition"].value_counts().items()),
        flush=True,
    )
    _update_compare()


# %%
if __name__ == "__main__":
    run(SUBSYSTEM, "1M")
