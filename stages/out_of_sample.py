"""Out of sample: the crisis state of the main cell against the VIX on epochs its fit never saw."""

# %%
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import (
    B_F1,
    COMPARE_DIR,
    FEATURE_SETS,
    MARKETS,
    OOS_FIRST_YEAR,
    OOS_SPLIT_DATE,
    SCALES,
    TRAJECTORY_CELL,
    TRAJECTORY_K,
    VALIDATION_MARKETS,
    VIX_CRISIS,
    block_length,
    processed_dir,
    results_dir,
)
from src import plots
from src.data import check_cache_params
from src.stats import (
    crisis_scores,
    f1_bootstrap,
    feature_space,
    fit_out_of_sample,
    garch_volatility,
    same_epochs,
    split_block,
    walk_forward_blocks,
)

warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")

NAMES = [f"S{s + 1}" for s in range(TRAJECTORY_K)]
COLUMN = f"{TRAJECTORY_CELL} k{TRAJECTORY_K}"


def _update_compare():
    tables = []
    for scale in SCALES:
        for market in MARKETS:
            path = os.path.join(results_dir(market, scale), "oos_validation.csv")
            if not os.path.exists(path):
                continue
            table = pd.read_csv(path)
            table.insert(0, "Market", market)
            table.insert(0, "Scale", scale)
            tables.append(table)
    if tables:
        os.makedirs(COMPARE_DIR, exist_ok=True)
        pd.concat(tables, ignore_index=True).to_csv(os.path.join(COMPARE_DIR, "oos_validation.csv"), index=False)


def _scheme(features, scheme, blocks, columns, mu):
    # codes -1: not tested or in a skipped block (its training epochs fill fewer than TRAJECTORY_K states)
    result = {
        "codes": np.full(len(features), -1),
        "block": np.full(len(features), "", dtype=object),
        "training": np.zeros(len(features), dtype=int),
        "status": np.full(len(features), "", dtype=object),
        "garch converged": np.full(len(features), "", dtype=object),
        "skipped": 0,
        "garch failed": 0,
    }
    for train, test in blocks:
        # no training window shares a day with a test window
        assert len(train) > 0 and features["End_Date"].iloc[train].max() < features["Date"].iloc[test].min()
        table = features[columns].copy()
        if "GARCH_Volatility" in columns:
            volatility, converged = garch_volatility(features["Index_Returns"].values, len(train))
            table["GARCH_Volatility"] = volatility
            result["garch failed"] += not converged
            result["garch converged"][test] = "yes" if converged else "no"
        year = str(features["End_Date"].iloc[test[0]].year)
        result["block"][test] = f"{OOS_SPLIT_DATE} on" if scheme == "split" else year
        result["training"][test] = len(train)
        fitted = fit_out_of_sample(table.values[train], table.values[test], mu[train], TRAJECTORY_K)
        if fitted is None:
            result["skipped"] += 1
            result["status"][test] = "skipped"
            continue
        result["codes"][test] = fitted[1]
        result["status"][test] = "fitted"
    return result


def run(market, scale):
    if market not in VALIDATION_MARKETS:
        print(f"out_of_sample: nothing to do for {market}", flush=True)
        return
    M, shift = SCALES[scale]
    data = processed_dir(market, scale)
    out = results_dir(market, scale)
    check_cache_params(market, scale)
    eigen = pd.read_csv(os.path.join(data, "eigen.csv"), parse_dates=["Date", "End_Date"])
    metrics = pd.read_csv(os.path.join(data, "metrics.csv"), parse_dates=["Date"])
    validation = pd.read_csv(os.path.join(data, "validation.csv"), parse_dates=["Date", "End_Date"])
    labels = pd.read_csv(os.path.join(out, "states_labels.csv"), parse_dates=["Date", "End_Date"])
    same_epochs(validation, eigen, "validation.csv")
    same_epochs(labels, eigen, "states_labels.csv")
    features = feature_space(metrics, eigen)
    features["End_Date"] = eigen["End_Date"].values
    mu = eigen["mu"].values
    crisis = validation["VIX_crisis"].values.astype(bool)
    in_sample = {"main": np.array([NAMES.index(s) for s in labels[COLUMN]])}
    mu_only = pd.read_csv(os.path.join(out, "states_mu_only.csv"), parse_dates=["Date", "End_Date"])
    same_epochs(mu_only, eigen, "states_mu_only.csv")
    in_sample["mu"] = np.array([NAMES.index(s) for s in mu_only[f"mu-only {COLUMN}"]])

    schemes = {
        "walk-forward": walk_forward_blocks(eigen["Date"], eigen["End_Date"], OOS_FIRST_YEAR),
        "split": [split_block(eigen["Date"], eigen["End_Date"], OOS_SPLIT_DATE)],
    }
    table = pd.DataFrame()
    table["Date"] = eigen["Date"]
    table["End_Date"] = eigen["End_Date"]
    table["VIX_crisis"] = crisis
    table["in sample"] = labels[COLUMN].values
    rows = []
    strips = [("in sample", in_sample["main"].astype(float))]
    names = list(FEATURE_SETS)
    for scheme, blocks in schemes.items():
        tested = np.concatenate([test for _, test in blocks])
        results = {name: _scheme(features, scheme, blocks, columns, mu) for name, columns in FEATURE_SETS.items()}
        codes = results["main"]["codes"]
        table[scheme] = [NAMES[c] if c >= 0 else "" for c in codes]
        table[f"{scheme} block"] = results["main"]["block"]
        table[f"{scheme} training epochs"] = results["main"]["training"]
        table[f"{scheme} mu"] = [NAMES[c] if c >= 0 else "" for c in results["mu"]["codes"]]
        for name in names:
            table[f"{scheme} status {name}"] = results[name]["status"]
        table[f"{scheme} GARCH converged"] = results["main"]["garch converged"]
        strips.append((scheme, np.where(codes >= 0, codes, np.nan)))
        # both feature sets score the same epochs, so a skipped block leaves its epochs out of both
        common = np.zeros(len(table), dtype=bool)
        common[tested] = True
        for name in names:
            common &= results[name]["codes"] >= 0
        table[f"{scheme} scored"] = common
        scored = np.flatnonzero(common)
        flags = np.column_stack([results[name]["codes"][scored] == TRAJECTORY_K - 1 for name in names])
        boot = f1_bootstrap(flags, crisis[scored], block_length(scale), B_F1)
        scheme_rows = {}
        for c, name in enumerate(names):
            row = {
                "scheme": scheme,
                "feature set": name,
                "test epochs": len(scored),
                "VIX_crisis epochs": int(crisis[scored].sum()),
                "crisis state epochs": int(flags[:, c].sum()),
            }
            row["precision"], row["recall"], row["F1"] = crisis_scores(flags[:, c], crisis[scored])
            row["F1 in sample"] = crisis_scores(in_sample[name][scored] == TRAJECTORY_K - 1, crisis[scored])[2]
            row["refits"] = len(blocks)
            row["refits skipped"] = results[name]["skipped"]
            row["GARCH refits not converged"] = results[name]["garch failed"]
            # crisis_scores gives 0 where a ratio is undefined
            notes = []
            if row["test epochs"] == 0:
                notes.append("no scored test epochs")
            if row["VIX_crisis epochs"] == 0:
                notes.append("no VIX crisis epochs: recall and F1 undefined")
            if row["crisis state epochs"] == 0:
                notes.append("no crisis state epochs: precision undefined")
            row["note"] = "; ".join(notes)
            scheme_rows[name] = row
        main, reference = names.index("main"), names.index("mu")
        scheme_rows["main"]["F1 main - mu"] = scheme_rows["main"]["F1"] - scheme_rows["mu"]["F1"]
        diff = boot[:, main] - boot[:, reference]
        scheme_rows["main"]["2.5%"] = np.percentile(diff, 2.5)
        scheme_rows["main"]["97.5%"] = np.percentile(diff, 97.5)
        rows += [scheme_rows[name] for name in names]
        print(
            f"  {scheme}: {len(scored)} test epochs, F1 main {scheme_rows['main']['F1']:.3f}, "
            f"mu {scheme_rows['mu']['F1']:.3f}, in sample {scheme_rows['main']['F1 in sample']:.3f}",
            flush=True,
        )
    table.to_csv(os.path.join(out, "oos_labels.csv"), index=False, date_format="%Y-%m-%d")
    pd.DataFrame(rows).to_csv(os.path.join(out, "oos_validation.csv"), index=False)

    title = f"{market} {scale} ({M}/{shift}), {TRAJECTORY_CELL}, out of sample from {OOS_FIRST_YEAR}"
    plots.states_timeline(
        eigen["End_Date"],
        strips,
        NAMES,
        (validation["VIX_close"].values, crisis, VIX_CRISIS),
        title,
        os.path.join(out, "oos_timeline.png"),
    )
    _update_compare()
