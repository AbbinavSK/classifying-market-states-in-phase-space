"""Part 6: the risk score, the expected Part 4 state at an epoch's position in (u, v)."""

# %%
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import (
    COMPARE_DIR,
    GRANGER_MAX_LAG,
    K_VALUES,
    MAIN_FEATURES,
    MARKETS,
    PATH_STEP,
    SCALES,
    TRAJECTORY_CELL,
    VALIDATION_MARKETS,
    processed_dir,
    results_dir,
)
from src import plots
from src.data import check_cache_params
from src.stats import (
    epoch_conditions,
    feature_space,
    fit_labels,
    granger_test,
    order_labels,
    phase_score,
    principal_components,
    same_epochs,
    score_field,
    state_gaussians,
)

RISK_MEASURES = ["Markowitz_Risk", "GARCH_Volatility"]


def _refit(features, columns, mu, k):
    labels, _ = fit_labels(principal_components(features[columns].values), TRAJECTORY_CELL, k)
    return None if len(np.unique(labels)) < k else order_labels(labels, mu)


def _update_compare():
    for name in ["risk_score_tests.csv", "risk_score_granger.csv"]:
        tables = []
        for scale in SCALES:
            for market in MARKETS:
                path = os.path.join(results_dir(market, scale), name)
                if not os.path.exists(path):
                    continue
                table = pd.read_csv(path)
                table.insert(0, "Market", market)
                table.insert(0, "Scale", scale)
                tables.append(table)
        if tables:
            os.makedirs(COMPARE_DIR, exist_ok=True)
            pd.concat(tables, ignore_index=True).to_csv(os.path.join(COMPARE_DIR, name), index=False)


def _granger(score, vix):
    series = {"risk score": score[::PATH_STEP], "VIX_close": vix[::PATH_STEP]}
    rows = []
    for cause, effect in [("risk score", "VIX_close"), ("VIX_close", "risk score")]:
        for lag in range(1, GRANGER_MAX_LAG + 1):
            F, p, n = granger_test(series[cause], series[effect], lag)
            rows.append({"cause": cause, "effect": effect, "lag": lag, "observations": n, "F": F, "p": p})
    return pd.DataFrame(rows)


def _score(market, scale, k, labels, features, metrics, data, out):
    M, shift = SCALES[scale]
    names = [f"S{s + 1}" for s in range(k)]
    column = f"{TRAJECTORY_CELL} k{k}"
    if labels[column].isna().all():
        raise ValueError(f"{column} was skipped in Part 4 (a state has no epochs): no score")
    codes = np.array([names.index(name) for name in labels[column]])
    mu = labels["mu"].values
    U = labels[["u", "v"]].values

    means, covs, shares = state_gaussians(U, codes, k)
    P, score = phase_score(U, means, covs, shares)
    refit = _refit(features, MAIN_FEATURES, mu, k)
    assert refit is not None and np.array_equal(refit, codes), f"the refit of {column} differs from states_labels.csv"

    epochs = pd.DataFrame()
    epochs["Date"] = labels["Date"]
    epochs["End_Date"] = labels["End_Date"]
    epochs["condition"] = epoch_conditions(labels["Date"], labels["End_Date"])["condition"].values
    epochs["u"] = U[:, 0]
    epochs["v"] = U[:, 1]
    for s in range(k):
        epochs[f"P {names[s]}"] = P[:, s]
    epochs["risk score"] = score
    epochs["mu"] = mu
    measures = ["mu"] + RISK_MEASURES
    for measure in RISK_MEASURES:
        epochs[measure] = metrics[measure].values
    if market in VALIDATION_MARKETS:
        validation = pd.read_csv(os.path.join(data, "validation.csv"), parse_dates=["Date", "End_Date"])
        same_epochs(validation, labels, "validation.csv")
        epochs["VIX_close"] = validation["VIX_close"].values
        measures.append("VIX_close")
        granger = _granger(score, epochs["VIX_close"].values)
        granger.insert(0, "k", k)
    else:
        granger = None
    epochs.to_csv(os.path.join(out, f"risk_score_epochs_k{k}.csv"), index=False, date_format="%Y-%m-%d")

    rows = []
    for measure in measures:
        values = epochs[measure].values
        row = {"measure": measure, "epochs": len(values)}
        row["rho risk score"] = spearmanr(score, values)[0]
        rows.append(row)
    tests = pd.DataFrame(rows)

    title = f"{market} {scale} ({M}/{shift}), {TRAJECTORY_CELL} k = {k}"
    grid_u, grid_v, field = score_field(U, means, covs, shares)
    plots.score_map(U, codes, means, grid_u, grid_v, field, names, title, os.path.join(out, f"risk_score_map_k{k}.png"))
    plots.score_scatter(
        score,
        [
            (r["measure"].replace("_", " "), epochs[r["measure"]].values, r["rho risk score"])
            for _, r in tests.iterrows()
        ],
        title,
        os.path.join(out, f"risk_score_scatter_k{k}.png"),
    )
    summary = ", ".join(f"{r['measure']} rho {r['rho risk score']:.2f}" for _, r in tests.iterrows())
    print(title, "|", summary, flush=True)
    tests.insert(0, "k", k)
    return tests, granger


def run(market, scale):
    data = processed_dir(market, scale)
    out = results_dir(market, scale)
    check_cache_params(market, scale)
    path = os.path.join(out, "states_labels.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: run the states stage first")
    labels = pd.read_csv(path, parse_dates=["Date", "End_Date"])
    eigen = pd.read_csv(os.path.join(data, "eigen.csv"), parse_dates=["Date", "End_Date"])
    metrics = pd.read_csv(os.path.join(data, "metrics.csv"), parse_dates=["Date"])
    same_epochs(eigen, labels, "eigen.csv")
    same_epochs(metrics, labels, "metrics.csv")
    features = feature_space(metrics, eigen)
    tests = []
    granger = []
    for k in K_VALUES:
        tests_k, granger_k = _score(market, scale, k, labels, features, metrics, data, out)
        tests.append(tests_k)
        if granger_k is not None:
            granger.append(granger_k)
    pd.concat(tests, ignore_index=True).round(3).to_csv(os.path.join(out, "risk_score_tests.csv"), index=False)
    if granger:
        # unrounded, so Table S3 rounds once
        pd.concat(granger, ignore_index=True).to_csv(os.path.join(out, "risk_score_granger.csv"), index=False)
    _update_compare()


# %%
if __name__ == "__main__":
    run("SP500", "1M")
