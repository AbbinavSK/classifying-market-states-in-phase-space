"""Regression check: the caches and results against the code; the checks are listed in docs/contributing.md."""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import (
    ALGORITHMS,
    BUBBLE_MARKETS,
    CORR_THRESHOLD,
    K_VALUES,
    MAIN_FEATURES,
    MARKETS,
    SCALES,
    SUBSYSTEM,
    SUBSYSTEM_MARKET,
    TRAJECTORY_CELL,
    TRAJECTORY_K,
    TRANSITION_STEPS,
    VALIDATION_MARKETS,
    processed_dir,
    results_dir,
)
from src.data import load_prices, load_vix, log_returns, validation_table
from src.eigen import eigen_entropy_epochs
from src.features import feature_table
from src.stats import crisis_scores, feature_space, fit_labels, order_labels, principal_components

warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")

FAILURES = []
FEATURE_EPOCHS = 5
MARKOWITZ_RTOL = 1e-3
MARKOWITZ_ATOL = 1e-5


def report(name, ok, detail):
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


def check_eigen(market, scale, returns):
    data = processed_dir(market, scale)
    cached = pd.read_csv(os.path.join(data, "eigen.csv"), parse_dates=["Date", "End_Date"])
    new = eigen_entropy_epochs(returns, *SCALES[scale])
    same_columns = list(new.columns) == list(cached.columns)
    report(f"1 {market} {scale} eigen.csv columns", same_columns, f"{list(cached.columns)}")
    same_dates = (
        len(new) == len(cached)
        and (new["Date"].values == cached["Date"].values).all()
        and (new["End_Date"].values == cached["End_Date"].values).all()
    )
    columns = ["mu", "lambda_1", "H", "Hm", "Hgr", "H_minus_Hm", "H_minus_Hgr", "x", "y"]
    diff = np.max(np.abs(new[columns].values - cached[columns].values)) if same_dates else np.inf
    report(f"1 {market} {scale} eigen.csv", same_dates and diff < 1e-12, f"max abs difference {diff:.1e}")
    if market in VALIDATION_MARKETS:
        cached = pd.read_csv(
            os.path.join(data, "validation.csv"), parse_dates=["Date", "End_Date"], float_precision="round_trip"
        )
        same = cached.equals(validation_table(new, load_vix()))
        report(f"1 {market} {scale} validation.csv", same, "identical" if same else "differs")


def check_features(market, scale, prices):
    cached = pd.read_csv(os.path.join(processed_dir(market, scale), "metrics.csv"), parse_dates=["Date"])
    new = feature_table(prices, *SCALES[scale], CORR_THRESHOLD, n_epochs=FEATURE_EPOCHS)
    same = (cached["Date"].values[:FEATURE_EPOCHS] == new["Date"].values).all()
    report(f"2 {market} {scale} metrics.csv dates", same, "")
    failed = []
    worst = 0.0
    for column in new.columns.drop("Date"):
        old = cached[column].values[:FEATURE_EPOCHS]
        diff = np.abs(old - new[column].values)
        worst = max(worst, diff.max())
        tolerance = MARKOWITZ_RTOL * np.abs(old) + MARKOWITZ_ATOL if column == "Markowitz_Risk" else 1e-12
        if not np.all(diff <= tolerance):
            failed.append(column)
    report(
        f"2 {market} {scale} metrics.csv features",
        not failed,
        f"max abs difference {worst:.1e}; outside tolerance: {failed if failed else 'none'}",
    )


def check_states(market, scale):
    data = processed_dir(market, scale)
    eigen = pd.read_csv(os.path.join(data, "eigen.csv"))
    X = principal_components(feature_space(pd.read_csv(os.path.join(data, "metrics.csv")), eigen)[MAIN_FEATURES].values)
    crisis = pd.read_csv(os.path.join(data, "validation.csv"))["VIX_crisis"].values.astype(bool)
    stored = pd.read_csv(os.path.join(results_dir(market, scale), "states_validation.csv"))
    stored = stored[stored["feature set"] == "main"].set_index(["k", "algorithm"])
    for k in K_VALUES:
        for algorithm in ALGORITHMS:
            labels, _ = fit_labels(X, algorithm, k)
            row = stored.loc[(k, algorithm)]
            if len(np.unique(labels)) < k:
                report(f"3 {market} {scale} k={k} {algorithm} skipped", bool(row["empty state"]), "empty state")
                continue
            f1 = crisis_scores(order_labels(labels, eigen["mu"].values) == k - 1, crisis)[2]
            report(f"3 {market} {scale} k={k} {algorithm} F1", round(f1, 3) == row["F1"], f"{f1:.3f} vs {row['F1']}")


def read(market, scale, name, **kwargs):
    return pd.read_csv(os.path.join(results_dir(market, scale), name), float_precision="round_trip", **kwargs)


def close(name, a, b, tolerance=1e-12):
    ok = (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and abs(float(a) - float(b)) <= tolerance)
    if not ok:
        report(name, False, f"recounted {a}, saved {b}")
    return ok


def check_benchmark(market, scale):
    shift = SCALES[scale][1]
    k = TRAJECTORY_K
    labels = read(market, scale, "states_labels.csv")
    side = read(market, scale, "states_mu_only.csv")
    epochs = read(market, scale, "trajectories_epochs.csv")
    summary = read(market, scale, "benchmark_summary.csv")
    transitions = read(market, scale, "benchmark_transitions.csv")
    episodes = read(market, scale, "benchmark_episodes.csv")
    main = f"{TRAJECTORY_CELL} k{k}"
    assert (side["Date"] == labels["Date"]).all() and (epochs["Date"] == labels["Date"]).all()
    assert (side["End_Date"] == labels["End_Date"]).all() and (epochs["End_Date"] == labels["End_Date"]).all()
    g = labels[main].str[1:].astype(int).values
    mu_only = f"mu-only {TRAJECTORY_CELL} k{k}"
    b = side[mu_only].str[1:].astype(int).values
    means = [labels["mu"].values[b == s].mean() for s in range(1, k + 1)]
    fits = read(market, scale, "states_fits.csv").set_index(["k", "algorithm"]).loc[(k, TRAJECTORY_CELL)]
    ok = (side[main] == labels[main]).all() and bool(np.all(np.diff(means) > 0))
    ok = ok and round(float(np.mean(g == b)), 3) == fits["mu-only agreement"]
    ok = ok and all(np.sum(g == s) == fits[f"epochs S{s}"] for s in range(1, k + 1))
    if market in VALIDATION_MARKETS:
        valid = read(market, scale, "states_validation.csv").set_index(["feature set", "k", "algorithm"])
        ok = ok and int(np.sum(b == k)) == valid.loc[("mu", k, TRAJECTORY_CELL), "crisis state epochs"]
    report(f"4 {market} {scale} mu-only states and occupancy", ok, f"{len(g)} epochs")
    seqs = {main: g, mu_only: b}
    crisis = (epochs["condition"] == "crisis").values
    normal = (epochs["condition"] == "normal").values
    before = len(FAILURES)

    def row(measure, step=None, state=None):
        r = summary[summary["measure"] == measure]
        r = r[r["step"].isna()] if step is None else r[r["step"] == step]
        r = r[r["state"].isna()] if state is None else r[r["state"] == state]
        assert len(r) == 1, (measure, step, state)
        return r.iloc[0]

    for method, x in seqs.items():
        name = f"4 {market} {scale} {method}"
        for h in TRANSITION_STEPS:
            a, z = x[:-h], x[h:]
            here = transitions[(transitions["method"] == method) & (transitions["step"] == h)]
            close(f"{name} pairs {h}", len(x) - h, here["count"].sum())
            close(f"{name} persistence {h}", np.mean(a == z), row("persistence", h)[f"value {method}"])
            for s in range(1, k + 1):
                stay = row("stay", h, f"S{s}")
                close(f"{name} stay {h} S{s} numerator", np.sum((a == s) & (z == s)), stay[f"numerator {method}"])
                close(f"{name} stay {h} S{s} denominator", np.sum(a == s), stay[f"denominator {method}"])
            moves = np.sum(((a == 1) & (z == k)) | ((a == k) & (z == 1)))
            close(f"{name} extreme moves {h}", moves, row("extreme moves", h)[f"numerator {method}"])
        change = np.flatnonzero(np.diff(x)) + 1
        days = np.diff(np.r_[0, change, len(x)]) * shift
        first = x[np.r_[0, change]]
        for s in range(1, k + 1):
            close(f"{name} epochs S{s}", np.sum(x == s), row("epochs", None, f"S{s}")[f"value {method}"])
            close(f"{name} runs S{s}", np.sum(first == s), row("runs", None, f"S{s}")[f"value {method}"])
            close(
                f"{name} median days S{s}",
                np.median(days[first == s]) if np.any(first == s) else np.nan,
                row("median residence (days)", None, f"S{s}")[f"value {method}"],
            )
        top = row(f"P(S{k} | crisis)")
        close(f"{name} P(Sk | crisis) numerator", np.sum((x == k) & crisis), top[f"numerator {method}"])
        close(f"{name} P(Sk | crisis) denominator", np.sum(crisis), top[f"denominator {method}"])
        close(f"{name} P(crisis | Sk) denominator", np.sum(x == k), row(f"P(crisis | S{k})")[f"denominator {method}"])
        close(
            f"{name} P(Sk | normal) numerator",
            np.sum((x == k) & normal),
            row(f"P(S{k} | normal)")[f"numerator {method}"],
        )
        for _, episode in episodes.iterrows():
            index = np.flatnonzero(epochs["episode"].values == episode["episode"])
            close(f"{name} {episode['episode']} segments", np.sum(np.diff(index) > 1) + 1, episode["segments"])
            ok = f"S{x[index[-1]]}" == episode[f"end state {method}"]
            if not ok:
                report(f"{name} {episode['episode']} end state", False, f"recounted S{x[index[-1]]}")
    defined = summary["difference"].notna()
    values = summary.loc[defined, [f"value {method}" for method in seqs]].values
    ok = np.allclose(values[:, 0] - values[:, 1], summary.loc[defined, "difference"].values, rtol=0, atol=1e-12)
    report(f"4 {market} {scale} benchmark differences", ok, f"{int(defined.sum())} rows")
    report(f"4 {market} {scale} benchmark recounts", len(FAILURES) == before, "transitions, runs, conditions, episodes")


def check_scores(market, scale):
    for k in K_VALUES:
        table = read(market, scale, f"risk_score_epochs_k{k}.csv")
        P = table[[f"P S{s + 1}" for s in range(k)]].values
        ok = (P >= 0).all() and np.allclose(P.sum(axis=1), 1, rtol=0, atol=1e-9)
        ok = ok and np.allclose(P @ (np.arange(k) / (k - 1)), table["risk score"].values, rtol=0, atol=1e-12)
        report(f"4 {market} {scale} risk score k={k}", ok, f"{len(table)} epochs")


def check_subsystem(scale):
    table = read(SUBSYSTEM, scale, "subsystem_epochs.csv")
    ok = True
    for name in [SUBSYSTEM, SUBSYSTEM_MARKET]:
        labels = read(name, scale, "states_labels.csv").set_index("End_Date")
        ok = ok and table["End_Date"].isin(labels.index).all()
        here = labels.loc[table["End_Date"]]
        ok = ok and (here["Date"].values == table["Date"].values).all()
        ok = ok and (here[f"{TRAJECTORY_CELL} k{TRAJECTORY_K}"].values == table[f"{name} state"].values).all()
        ok = ok and np.allclose(here["mu"].values, table[f"{name} mu"].values, rtol=0, atol=1e-12)
    ok = ok and len(table) == len(read(SUBSYSTEM, scale, "states_labels.csv"))
    report(f"4 {SUBSYSTEM} {scale} shared epochs", ok, f"{len(table)} epochs")


def check_bubbles(scale):
    shares = read(BUBBLE_MARKETS[-1], scale, "bubbles_shares.csv")
    summary = read(BUBBLE_MARKETS[-1], scale, "bubbles_summary.csv")
    ok = True
    for name in BUBBLE_MARKETS:
        epochs = read(name, scale, "trajectories_epochs.csv")
        ok = ok and int(summary.loc[summary["basket"] == name, "epochs"].iloc[0]) == len(epochs)
        for condition, count in epochs["condition"].value_counts().items():
            here = shares[(shares["basket"] == name) & (shares["condition"] == condition)]
            ok = ok and len(here) == 1 and int(here["epochs"].iloc[0]) == count
    report(f"4 bubble baskets {scale} epochs per condition", ok, ", ".join(BUBBLE_MARKETS))


def check_out_of_sample(market, scale):
    labels = read(market, scale, "oos_labels.csv")
    scores = read(market, scale, "oos_validation.csv")
    actual = labels["VIX_crisis"].values.astype(bool)
    top = f"S{TRAJECTORY_K}"
    for scheme in scores["scheme"].unique():
        common = labels[f"{scheme} scored"].values.astype(bool)
        ok = ((labels[scheme].fillna("") != "") & (labels[f"{scheme} mu"].fillna("") != "")).values[common].all()
        for column, name in [(scheme, "main"), (f"{scheme} mu", "mu")]:
            flag = labels[column].values[common] == top
            a = actual[common]
            saved = scores[(scores["scheme"] == scheme) & (scores["feature set"] == name)].iloc[0]
            tp = np.sum(a & flag)
            precision = tp / flag.sum() if flag.sum() else 0.0
            recall = tp / a.sum() if a.sum() else 0.0
            f1 = 2 * tp / (2 * tp + np.sum(~a & flag) + np.sum(a & ~flag)) if tp else 0.0
            ok = ok and int(saved["test epochs"]) == common.sum() and int(saved["VIX_crisis epochs"]) == a.sum()
            ok = ok and all(
                close(f"4 {market} {scale} oos {scheme} {name} {measure}", value, saved[measure])
                for measure, value in [("precision", precision), ("recall", recall), ("F1", f1)]
            )
        report(f"4 {market} {scale} out of sample {scheme}", ok, f"{int(common.sum())} common test epochs")


def guarded(name, function, *args):
    try:
        function(*args)
    except Exception as error:
        report(f"{name} raised", False, f"{type(error).__name__}: {error}")


def main():
    parser = argparse.ArgumentParser()
    # together they would skip every check and still pass
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true")
    modes.add_argument("--results", action="store_true")
    args = parser.parse_args()
    for market in MARKETS if not args.results else []:
        prices = load_prices(market)
        returns = log_returns(prices)
        for scale in SCALES:
            print(market, scale, flush=True)
            guarded(f"1 {market} {scale}", check_eigen, market, scale, returns)
            if not args.quick:
                guarded(f"2 {market} {scale}", check_features, market, scale, prices)
    if not args.quick and not args.results:
        print("Part 4, SP500 1M", flush=True)
        guarded("3 SP500 1M", check_states, "SP500", "1M")
    if not args.quick:
        print("the saved results", flush=True)
        for scale in SCALES:
            for market in MARKETS:
                guarded(f"4 {market} {scale} benchmark", check_benchmark, market, scale)
                guarded(f"4 {market} {scale} risk score", check_scores, market, scale)
                if market in VALIDATION_MARKETS:
                    guarded(f"4 {market} {scale} out of sample", check_out_of_sample, market, scale)
            guarded(f"4 {SUBSYSTEM} {scale} section 7", check_subsystem, scale)
            guarded(f"4 bubble baskets {scale}", check_bubbles, scale)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} checks: {FAILURES}", flush=True)
        sys.exit(1)
    print("all checks passed", flush=True)


if __name__ == "__main__":
    main()
