"""Part 5: the Part 4 states in normal, bubble, crisis and recovery conditions; fits nothing."""

# %%
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import (
    ALGORITHMS,
    B_PERIODS,
    BENCHMARK_MIN_COUNT,
    BENCHMARK_MIN_VALID,
    COMPARE_DIR,
    CONDITIONS,
    K_VALUES,
    MARKETS,
    PATH_STEP,
    SCALES,
    TRAJECTORY_CELL,
    TRAJECTORY_K,
    TRANSITION_STEPS,
    block_length,
    results_dir,
)
from src import plots
from src.data import check_cache_params, load_index
from src.stats import (
    epoch_conditions,
    market_conditions,
    paired_ratio_bootstrap,
    run_lengths,
    same_epochs,
    state_bootstrap,
    transition_matrix,
)

FIGURE_CONDITIONS = ["normal", "bubble", "crisis", "recovery"]  # unclassified epochs are in the tables only
METHODS = [f"{TRAJECTORY_CELL} k{TRAJECTORY_K}", f"mu-only {TRAJECTORY_CELL} k{TRAJECTORY_K}"]
BENCHMARK_TABLES = [
    "benchmark_summary.csv",
    "benchmark_transitions.csv",
    "benchmark_runs.csv",
    "benchmark_conditions.csv",
    "benchmark_episodes.csv",
    "benchmark_sensitivity.csv",
]


def _codes(column, names):
    if column.isna().all():
        return None
    return np.array([names.index(name) for name in column])


def _tables(labels, conditions, scale, k):
    names = [f"S{s + 1}" for s in range(k)]
    epochs = pd.DataFrame()
    epochs["Date"] = labels["Date"]
    epochs["End_Date"] = labels["End_Date"]
    epochs["condition"] = conditions["condition"].values
    epochs["episode"] = conditions["episode"].values
    epochs["mu"] = labels["mu"]
    epochs["u"] = labels["u"]
    epochs["v"] = labels["v"]
    for algorithm in ALGORITHMS:
        epochs[f"{algorithm} k{k}"] = labels[f"{algorithm} k{k}"]
    runs = (epochs["episode"] != epochs["episode"].shift()).cumsum()

    rows = []
    for algorithm in ALGORITHMS:
        codes = _codes(epochs[f"{algorithm} k{k}"], names)
        for condition in CONDITIONS:
            inside = (epochs["condition"] == condition).values
            row = {"algorithm": algorithm, "condition": condition, "epochs": int(inside.sum())}
            counts = np.zeros((k, k), dtype=int)
            for s in range(k):
                empty = codes is None or not inside.any()
                row[f"share {names[s]}"] = np.nan if empty else float(np.mean(codes[inside] == s))
            starts = []
            ends = []
            if codes is not None:
                for _, run in epochs[inside].groupby(runs[inside]):
                    here = codes[run.index]
                    counts += transition_matrix(here, k, PATH_STEP)[0]
                    starts += list(here[:-PATH_STEP])
                    ends += list(here[PATH_STEP:])
            totals = counts.sum(axis=1)
            for s in range(k):
                for t in range(k):
                    row[f"{names[s]} -> {names[t]}"] = counts[s, t] / totals[s] if totals[s] > 0 else np.nan
            crisis = names[-1]
            for column in [f"share {crisis}", f"{crisis} -> {crisis}"]:
                row[f"{column} 2.5%"] = np.nan
                row[f"{column} 97.5%"] = np.nan
            if codes is not None and inside.any():
                boot = state_bootstrap(
                    codes[inside], np.array(starts), np.array(ends), k - 1, block_length(scale), B_PERIODS
                )
                for j, column in enumerate([f"share {crisis}", f"{crisis} -> {crisis}"]):
                    if np.isfinite(boot[:, j]).any():
                        row[f"{column} 2.5%"] = np.nanpercentile(boot[:, j], 2.5)
                        row[f"{column} 97.5%"] = np.nanpercentile(boot[:, j], 97.5)
            rows.append(row)
    condition_table = pd.DataFrame(rows)

    codes = _codes(epochs[f"{TRAJECTORY_CELL} k{k}"], names)
    rows = []
    for _, run in epochs.groupby(runs, sort=False):
        here = codes[run.index] if codes is not None else None
        row = {
            "condition": run["condition"].iloc[0],
            "episode": run["episode"].iloc[0],
            "first End_Date": run["End_Date"].iloc[0].strftime("%Y-%m-%d"),
            "last End_Date": run["End_Date"].iloc[-1].strftime("%Y-%m-%d"),
            "epochs": len(run),
        }
        for s in range(k):
            row[f"share {names[s]}"] = np.nan if here is None else float(np.mean(here == s))
        row["start state"] = None if here is None else names[here[0]]
        row["end state"] = None if here is None else names[here[-1]]
        row["ends where it started"] = None if here is None else ("yes" if here[0] == here[-1] else "no")
        row["state changes"] = None if here is None else int(np.sum(here[1:] != here[:-1]))
        rows.append(row)
    episode_table = pd.DataFrame(rows)
    return epochs, condition_table, episode_table


def _reference(labels, out):
    path = os.path.join(out, "states_mu_only.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: run the states stage first")
    reference = pd.read_csv(path, parse_dates=["Date", "End_Date"], float_precision="round_trip")
    main, mu_only = METHODS
    stale = f"{path} does not match states_labels.csv: run the states stage again"
    if list(reference.columns) != ["Date", "End_Date", "mu", main, mu_only] or main not in labels.columns:
        raise RuntimeError(f"{stale} (columns)")
    try:
        same_epochs(reference, labels, "states_mu_only.csv")
    except ValueError as error:
        raise RuntimeError(f"{stale} ({error})")
    mu = reference["mu"].values.astype(float)
    if not (np.isfinite(mu).all() and np.array_equal(mu, labels["mu"].values.astype(float))):
        raise RuntimeError(f"{stale} (mu)")
    if not reference[main].equals(labels[main]):
        raise RuntimeError(f"{stale} (the main cell)")
    names = [f"S{s + 1}" for s in range(TRAJECTORY_K)]
    for column in [main, mu_only]:
        empty = reference[column].isna()
        if empty.all():
            continue
        if empty.any():
            raise RuntimeError(f"{stale} (blank states in {column})")
        if not reference[column].isin(names).all():
            raise RuntimeError(f"{stale} (a state of {column} is not one of {names})")
        codes = _codes(reference[column], names)
        if len(np.unique(codes)) < TRAJECTORY_K:
            raise RuntimeError(f"{stale} (a state of {column} has no epochs)")
        means = [mu[codes == s].mean() for s in range(TRAJECTORY_K)]
        if not np.all(np.diff(means) > 0):
            raise RuntimeError(f"{stale} (the states of {column} are not numbered by mean mu)")
    return reference


def _benchmark_row(measure, step, state, numerators, denominators, boot=None):
    # a resample where either ratio is undefined is dropped from both sides
    row = {"measure": measure, "step": step, "state": state}
    values = []
    for method, numerator, denominator in zip(METHODS, numerators, denominators):
        row[f"numerator {method}"] = np.nan if denominator is None else numerator
        row[f"denominator {method}"] = np.nan if denominator is None else denominator
        if denominator is None:
            value = numerator
        else:
            value = numerator / denominator if denominator > 0 else np.nan
        row[f"value {method}"] = value
        values.append(value)
    row["difference"] = values[0] - values[1]
    row["2.5%"] = np.nan
    row["97.5%"] = np.nan
    row["valid resamples"] = np.nan
    row["note"] = ""
    if boot is not None:
        valid = np.isfinite(boot).all(axis=1)
        row["valid resamples"] = int(valid.sum())
        notes = []
        if valid.any():
            row["2.5%"], row["97.5%"] = np.percentile(boot[valid, 0] - boot[valid, 1], [2.5, 97.5])
            if row["2.5%"] == row["97.5%"]:
                notes.append("no width")
        if min(denominators) < BENCHMARK_MIN_COUNT:
            notes.append("sparse")
        if valid.sum() < BENCHMARK_MIN_VALID * len(boot):
            notes.append("unstable")
        row["note"] = "uninformative: " + ", ".join(notes) if notes else ""
    return row


def _benchmark(epochs, reference, scale):
    k = TRAJECTORY_K
    names = [f"S{s + 1}" for s in range(k)]
    codes = [_codes(reference[method], names) for method in METHODS]
    if any(c is None for c in codes):
        return None
    shift = SCALES[scale][1]
    block = block_length(scale)
    n = len(epochs)
    top = k - 1
    summary = [_benchmark_row("agreement", None, "", [int(np.sum(codes[0] == codes[1]))] * 2, [n, n])]
    for s in range(k):
        summary.append(_benchmark_row("epochs", None, names[s], [int(np.sum(c == s)) for c in codes], [None, None]))

    # the intervals resample the pairs' contributions in time order
    transitions = []
    for step in TRANSITION_STEPS:
        pairs = n - step
        counts = []
        for method, c in zip(METHODS, codes):
            count, share = transition_matrix(c, k, step)
            assert count.sum() == pairs
            counts.append(count)
            for s in range(k):
                for t in range(k):
                    transitions.append(
                        {
                            "method": method,
                            "step": step,
                            "from": names[s],
                            "to": names[t],
                            "count": count[s, t],
                            "share": share[s, t],
                        }
                    )
        same = np.column_stack([c[:-step] == c[step:] for c in codes])
        summary.append(
            _benchmark_row(
                "persistence",
                step,
                "",
                [np.trace(c) for c in counts],
                [pairs, pairs],
                paired_ratio_bootstrap(same, np.ones(same.shape), block, B_PERIODS),
            )
        )
        for s in range(k):
            boot = None
            if s == top:
                stay = np.column_stack([(c[:-step] == top) & (c[step:] == top) for c in codes])
                leaving = np.column_stack([c[:-step] == top for c in codes])
                boot = paired_ratio_bootstrap(stay, leaving, block, B_PERIODS)
            summary.append(
                _benchmark_row("stay", step, names[s], [c[s, s] for c in counts], [c[s].sum() for c in counts], boot)
            )
        summary.append(
            _benchmark_row(f"{names[0]} -> {names[-1]}", step, "", [c[0, top] for c in counts], [pairs, pairs])
        )
        summary.append(
            _benchmark_row(f"{names[-1]} -> {names[0]}", step, "", [c[top, 0] for c in counts], [pairs, pairs])
        )
        summary.append(
            _benchmark_row("extreme moves", step, "", [c[0, top] + c[top, 0] for c in counts], [pairs, pairs])
        )

    # the first and last runs may be cut by the sample's ends
    runs = []
    for method, c in zip(METHODS, codes):
        lengths = run_lengths(c, k, 1)
        for s in range(k):
            for j, length in enumerate(lengths[s]):
                boundary = []
                if s == c[0] and j == 0:
                    boundary.append("first")
                if s == c[-1] and j == len(lengths[s]) - 1:
                    boundary.append("last")
                runs.append(
                    {"method": method, "state": names[s], "days": length * shift, "boundary": " and ".join(boundary)}
                )
    runs = pd.DataFrame(runs)
    for s in range(k):
        days = [runs.loc[(runs["method"] == method) & (runs["state"] == names[s]), "days"] for method in METHODS]
        summary.append(_benchmark_row("runs", None, names[s], [len(d) for d in days], [None, None]))
        summary.append(_benchmark_row("mean residence (days)", None, names[s], [d.mean() for d in days], [None, None]))
        summary.append(
            _benchmark_row("median residence (days)", None, names[s], [d.median() for d in days], [None, None])
        )

    conditions = []
    for method, c in zip(METHODS, codes):
        for condition in CONDITIONS:
            inside = (epochs["condition"] == condition).values
            row = {"method": method, "condition": condition, "epochs": int(inside.sum())}
            for s in range(k):
                row[f"epochs {names[s]}"] = int(np.sum(c[inside] == s))
            for s in range(k):
                row[f"share {names[s]}"] = float(np.mean(c[inside] == s)) if inside.any() else np.nan
            conditions.append(row)
    conditions = pd.DataFrame(conditions)
    for method, c in zip(METHODS, codes):
        assert conditions.loc[conditions["method"] == method, f"epochs {names[-1]}"].sum() == np.sum(c == top)
    crisis = (epochs["condition"] == "crisis").values
    normal = (epochs["condition"] == "normal").values
    in_crisis = np.column_stack([(c == top) & crisis for c in codes])
    summary.append(
        _benchmark_row(
            f"P({names[-1]} | crisis)",
            None,
            "",
            list(in_crisis.sum(axis=0)),
            [int(crisis.sum())] * 2,
            paired_ratio_bootstrap(in_crisis, np.column_stack([crisis, crisis]), block, B_PERIODS),
        )
    )
    summary.append(
        _benchmark_row(
            f"P(crisis | {names[-1]})", None, "", list(in_crisis.sum(axis=0)), [int(np.sum(c == top)) for c in codes]
        )
    )
    summary.append(
        _benchmark_row(
            f"P({names[-1]} | normal)",
            None,
            "",
            [int(np.sum((c == top) & normal)) for c in codes],
            [int(normal.sum())] * 2,
        )
    )
    contrast = [
        np.mean(c[crisis] == top) - np.mean(c[normal] == top) if crisis.any() and normal.any() else np.nan
        for c in codes
    ]
    summary.append(
        _benchmark_row(f"P({names[-1]} | crisis) - P({names[-1]} | normal)", None, "", contrast, [None, None])
    )

    # a recovery broken by nested crises has several segments and ends with its last
    episodes = []
    for name in dict.fromkeys(epochs["episode"]):
        index = np.flatnonzero((epochs["episode"] == name).values)
        condition = epochs["condition"].iloc[index[0]]
        if condition not in ["crisis", "recovery"]:
            continue
        censored = []
        if index[0] == 0:
            censored.append("starts with the sample")
        if index[-1] == n - 1:
            censored.append("ends with the sample")
        row = {
            "episode": name,
            "condition": condition,
            "segments": int(np.sum(np.diff(index) > 1)) + 1,
            "epochs": len(index),
            "first End_Date": epochs["End_Date"].iloc[index[0]].strftime("%Y-%m-%d"),
            "last End_Date": epochs["End_Date"].iloc[index[-1]].strftime("%Y-%m-%d"),
            "censored": "; ".join(censored),
        }
        for method, c in zip(METHODS, codes):
            row[f"reaches {names[-1]} {method}"] = bool(np.any(c[index] == top))
            row[f"reaches {names[0]} {method}"] = bool(np.any(c[index] == 0))
            row[f"end state {method}"] = names[c[index[-1]]]
        episodes.append(row)
    # the columns are named, so a sample with no named crisis or recovery still writes their header
    columns = ["episode", "condition", "segments", "epochs", "first End_Date", "last End_Date", "censored"]
    for method in METHODS:
        columns += [f"reaches {names[-1]} {method}", f"reaches {names[0]} {method}", f"end state {method}"]
    episodes = pd.DataFrame(episodes, columns=columns)
    crises = episodes[episodes["condition"] == "crisis"]
    recoveries = episodes[episodes["condition"] == "recovery"]
    if len(crises):
        summary.append(
            _benchmark_row(
                f"named crises reaching {names[-1]}",
                None,
                "",
                [int(crises[f"reaches {names[-1]} {method}"].sum()) for method in METHODS],
                [len(crises)] * 2,
            )
        )
    if len(recoveries):
        summary.append(
            _benchmark_row(
                f"named recoveries reaching {names[0]}",
                None,
                "",
                [int(recoveries[f"reaches {names[0]} {method}"].sum()) for method in METHODS],
                [len(recoveries)] * 2,
            )
        )
        summary.append(
            _benchmark_row(
                f"named recoveries ending in {names[0]}",
                None,
                "",
                [int((recoveries[f"end state {method}"] == names[0]).sum()) for method in METHODS],
                [len(recoveries)] * 2,
            )
        )

    # neither method is refitted
    sensitivity = []
    for name in crises["episode"]:
        inside = crisis & (epochs["episode"] != name).values
        row = {"crisis left out": name, "crisis epochs": int(inside.sum())}
        for method, c in zip(METHODS, codes):
            row[f"P({names[-1]} | crisis) {method}"] = float(np.mean(c[inside] == top)) if inside.any() else np.nan
        row["difference"] = row[f"P({names[-1]} | crisis) {METHODS[0]}"] - row[f"P({names[-1]} | crisis) {METHODS[1]}"]
        sensitivity.append(row)
    columns = ["crisis left out", "crisis epochs"] + [f"P({names[-1]} | crisis) {method}" for method in METHODS]
    sensitivity = pd.DataFrame(sensitivity, columns=columns + ["difference"])
    return [pd.DataFrame(summary), pd.DataFrame(transitions), runs, conditions, episodes, sensitivity]


def _update_compare():
    names = ["trajectories_periods.csv", "trajectories_episodes.csv"] + BENCHMARK_TABLES
    for name in names:
        tables = []
        for scale in SCALES:
            for market in MARKETS:
                path = os.path.join(results_dir(market, scale), name)
                if not os.path.exists(path) or os.path.getsize(path) < 2:
                    continue
                table = pd.read_csv(path)
                if table.empty:
                    continue
                table.insert(0, "Market", market)
                table.insert(0, "Scale", scale)
                tables.append(table)
        if tables:
            os.makedirs(COMPARE_DIR, exist_ok=True)
            pd.concat(tables, ignore_index=True).to_csv(os.path.join(COMPARE_DIR, name), index=False)
    dates, close = load_index()
    crises = market_conditions(dates, close)[2]
    os.makedirs(COMPARE_DIR, exist_ok=True)
    crises.round({"drawdown": 3, "rise into the peak": 3}).to_csv(
        os.path.join(COMPARE_DIR, "trajectories_crises.csv"), index=False, date_format="%Y-%m-%d"
    )


def run(market, scale):
    M, shift = SCALES[scale]
    out = results_dir(market, scale)
    # the labels are only as current as the caches they were fitted on
    check_cache_params(market, scale)
    path = os.path.join(out, "states_labels.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: run the states stage first")
    # pandas' default parser can change the last bits, so mu would rank differently than in states
    labels = pd.read_csv(path, parse_dates=["Date", "End_Date"], float_precision="round_trip")
    reference = _reference(labels, out)
    conditions = epoch_conditions(labels["Date"], labels["End_Date"])
    condition_tables = []
    for k in K_VALUES:
        epochs_k, condition_k, episodes_k = _tables(labels, conditions, scale, k)
        names = [f"S{s + 1}" for s in range(k)]
        shown = condition_k[condition_k["condition"].isin(FIGURE_CONDITIONS)]
        plots.period_shares(
            shown, names, f"{market} {scale} ({M}/{shift}), k = {k}", os.path.join(out, f"trajectories_shares_k{k}.png")
        )
        condition_k.insert(0, "k", k)
        condition_tables.append(condition_k)
        if k == TRAJECTORY_K:
            epochs, episode_table = epochs_k, episodes_k
    epochs.to_csv(os.path.join(out, "trajectories_epochs.csv"), index=False, date_format="%Y-%m-%d")
    periods = pd.concat(condition_tables, ignore_index=True).round(3)
    periods.to_csv(os.path.join(out, "trajectories_periods.csv"), index=False)
    episode_table.round(3).to_csv(os.path.join(out, "trajectories_episodes.csv"), index=False)
    # unrounded
    benchmark = _benchmark(epochs, reference, scale)
    if benchmark is None:
        print(f"{market} {scale}: the main cell or its mu-only fit was skipped, no benchmark tables", flush=True)
        for name in BENCHMARK_TABLES:
            if os.path.exists(os.path.join(out, name)):
                os.remove(os.path.join(out, name))
    else:
        for name, table in zip(BENCHMARK_TABLES, benchmark):
            table.to_csv(os.path.join(out, name), index=False)

    title = f"{market} {scale} ({M}/{shift}), {TRAJECTORY_CELL} k = {TRAJECTORY_K}"
    names = [f"S{s + 1}" for s in range(TRAJECTORY_K)]
    U = labels[["u", "v"]].values
    codes = _codes(epochs[f"{TRAJECTORY_CELL} k{TRAJECTORY_K}"], names)
    runs = (epochs["episode"] != epochs["episode"].shift()).cumsum()
    panels = {condition: [] for condition in ["crisis", "bubble", "recovery"]}
    if codes is not None:
        for _, run in epochs.groupby(runs, sort=False):
            condition = run["condition"].iloc[0]
            if condition in panels:
                index = run.index.values
                panels[condition].append((run["episode"].iloc[0], index, codes[index]))
        ordered = panels["crisis"] + panels["bubble"] + panels["recovery"]
        if ordered:
            plots.trajectory_paths(U, ordered, names, title, os.path.join(out, "trajectories_paths.png"))
    counts = epochs["condition"].value_counts().reindex(CONDITIONS, fill_value=0).to_dict()
    print(title, "| epochs per condition:", counts, "| episodes:", len(episode_table), flush=True)
    _update_compare()


# %%
if __name__ == "__main__":
    run("SP500", "1M")
