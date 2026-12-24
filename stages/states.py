"""Part 4: the states of K-means, a Gaussian mixture and an HMM at every k, read in (u, v)."""

# %%
import os
import sys
import warnings
from math import ceil

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import (
    ALGORITHMS,
    B_F1,
    COMPARE_DIR,
    FEATURE_SETS,
    K_VALUES,
    MAIN_FEATURES,
    MARKETS,
    PATH_STEP,
    PCA_VARIANCE,
    SCALES,
    SEED_REPEATS,
    TRAJECTORY_CELL,
    TRAJECTORY_K,
    TRANSITION_STEPS,
    VALIDATION_MARKETS,
    VIX_CRISIS,
    block_length,
    processed_dir,
    results_dir,
)
from src import plots
from src.data import EVENTS, check_cache_params
from src.eigen import phase_coordinates
from src.stats import (
    crisis_scores,
    f1_bootstrap,
    feature_space,
    fit_labels,
    order_labels,
    pca_table,
    principal_components,
    run_lengths,
    same_epochs,
    transition_matrix,
)

warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")

PROFILE_MEASURES = ["GARCH_Volatility", "Markowitz_Risk", "Index_Returns"]
COMPARE_TABLES = [
    "states_fits.csv",
    "states_validation.csv",
    "states_f1_differences.csv",
    "states_seed_sensitivity.csv",
    "states_seed_repeats.csv",
    "states_drift.csv",
    "states_transitions.csv",
    "states_residence.csv",
    "states_profile.csv",
    "states_pca.csv",
]


def _state_names(k):
    return [f"S{s + 1}" for s in range(k)]


def _difference(f1, boot, fitted, key_a, key_b):
    if key_a not in f1 or key_b not in f1:
        return np.nan, np.nan, np.nan
    diff = boot[:, fitted.index(key_a)] - boot[:, fitted.index(key_b)]
    return round(f1[key_a] - f1[key_b], 3), round(np.percentile(diff, 2.5), 3), round(np.percentile(diff, 97.5), 3)


def _update_compare():
    summaries = []
    collected = {name: [] for name in COMPARE_TABLES}
    for market in MARKETS:
        for scale in SCALES:
            out = results_dir(market, scale)
            if not os.path.exists(os.path.join(out, "states_summary.csv")):
                continue
            summary = pd.read_csv(os.path.join(out, "states_summary.csv")).set_index("quantity")["value"]
            summary.name = f"{market} {scale}"
            summaries.append(summary)
            for name in COMPARE_TABLES:
                # the validation tables exist for the validated markets only
                if os.path.exists(os.path.join(out, name)):
                    table = pd.read_csv(os.path.join(out, name))
                    table.insert(0, "Market", market)
                    table.insert(0, "Scale", scale)
                    collected[name].append(table)
    if not summaries:
        return
    os.makedirs(COMPARE_DIR, exist_ok=True)
    pd.concat(summaries, axis=1).to_csv(os.path.join(COMPARE_DIR, "states_summary.csv"))
    for name in COMPARE_TABLES:
        if collected[name]:
            pd.concat(collected[name], ignore_index=True).to_csv(os.path.join(COMPARE_DIR, name), index=False)
    print("wrote the compare tables of Part 4 in", COMPARE_DIR, flush=True)


def run(market, scale):
    M, shift = SCALES[scale]
    data = processed_dir(market, scale)
    out = results_dir(market, scale)
    os.makedirs(out, exist_ok=True)
    title = f"{market} {scale} ({M}/{shift})"
    check_cache_params(market, scale)

    eigen = pd.read_csv(os.path.join(data, "eigen.csv"), parse_dates=["Date", "End_Date"])
    metrics = pd.read_csv(os.path.join(data, "metrics.csv"), parse_dates=["Date"])
    features = feature_space(metrics, eigen)
    validated = market in VALIDATION_MARKETS
    if validated:
        validation = pd.read_csv(os.path.join(data, "validation.csv"), parse_dates=["Date", "End_Date"])
        same_epochs(validation, eigen, "validation.csv")
    assert not features[MAIN_FEATURES].isna().any().any(), "missing feature values"
    # step 5 must be the next window that shares no days, at every scale
    for M_scale, shift_scale in SCALES.values():
        assert ceil(M_scale / shift_scale) == 5 == PATH_STEP and 5 in TRANSITION_STEPS
    U = phase_coordinates(eigen)
    mu = eigen["mu"].values
    n = len(U)
    summary = {"epochs": n, "transition steps (epochs)": ", ".join(str(s) for s in TRANSITION_STEPS)}

    # an event outside the market's dates would stretch the date axis
    events = [
        (name, kind, pd.Timestamp(day))
        for name, kind, day in EVENTS
        if features["Date"].iloc[0] <= pd.Timestamp(day) <= features["Date"].iloc[-1]
    ]
    plots.feature_series(features, MAIN_FEATURES, events, title, os.path.join(out, "states_features.png"))

    # labelled[(k, algorithm)]: S1 ... Sk as 0 ... k-1, None when a state has no epochs
    X = principal_components(features[MAIN_FEATURES].values)
    summary["features"] = len(MAIN_FEATURES)
    summary[f"principal components ({PCA_VARIANCE:.0%} of the variance)"] = X.shape[1]
    pca = pca_table(features[MAIN_FEATURES].values, MAIN_FEATURES, mu)
    assert len(pca) == X.shape[1]
    pca.round(4).to_csv(os.path.join(out, "states_pca.csv"), index=False)
    X_mu = principal_components(features[FEATURE_SETS["mu"]].values)
    mu_labelled = {}
    for k in K_VALUES:
        for algorithm in ALGORITHMS:
            labels, _ = fit_labels(X_mu, algorithm, k)
            mu_labelled[(k, algorithm)] = None if len(np.unique(labels)) < k else order_labels(labels, mu)
    labelled = {}
    fits = []
    skipped = []
    for k in K_VALUES:
        for algorithm in ALGORITHMS:
            labels, diagnostics = fit_labels(X, algorithm, k)
            empty = len(np.unique(labels)) < k
            labelled[(k, algorithm)] = None if empty else order_labels(labels, mu)
            if empty:
                skipped.append(f"{algorithm} k={k}")
            row = {"k": k, "algorithm": algorithm, "empty state": empty}
            for s in range(max(K_VALUES)):
                row[f"epochs S{s + 1}"] = int(np.sum(labelled[(k, algorithm)] == s)) if not empty and s < k else np.nan
            mu_only = mu_labelled[(k, algorithm)]
            row["mu-only agreement"] = (
                np.nan if empty or mu_only is None else float(np.mean(labelled[(k, algorithm)] == mu_only))
            )
            for name in ["log-likelihood", "converged", "iterations", "inertia", "hmm seed kept", "hmm seed warned"]:
                row[name] = diagnostics.get(name, np.nan)
            fits.append(row)
    df_fits = pd.DataFrame(fits).round(3)
    df_fits["hmm seed kept"] = df_fits["hmm seed kept"].astype("Int64")
    df_fits.to_csv(os.path.join(out, "states_fits.csv"), index=False)
    summary["skipped cells (a state has no epochs)"] = "; ".join(skipped) if skipped else "none"

    panel_titles = {key: key[1] + (" (skipped)" if labelled[key] is None else "") for key in labelled}
    timeline_validation = None
    f1_text = []
    if validated:
        crisis = validation["VIX_crisis"].values.astype(bool)
        assert list(FEATURE_SETS) == ["main", "mu"], "the validation scores the main and the mu-only fits"
        set_labels = {}
        for name, fitted_set in [("main", labelled), ("mu", mu_labelled)]:
            for k in K_VALUES:
                for algorithm in ALGORITHMS:
                    set_labels[(name, k, algorithm)] = fitted_set[(k, algorithm)]
        fitted = [key for key in set_labels if set_labels[key] is not None]
        flags = np.column_stack([set_labels[key] == key[1] - 1 for key in fitted])
        boot = f1_bootstrap(flags, crisis, block_length(scale), B_F1)
        f1 = {}
        rows = []
        for key in set_labels:
            name, k, algorithm = key
            row = {"feature set": name, "k": k, "algorithm": algorithm, "empty state": set_labels[key] is None}
            if set_labels[key] is not None:
                i = fitted.index(key)
                row["VIX_crisis epochs"] = int(crisis.sum())
                row["crisis state epochs"] = int(flags[:, i].sum())
                row["precision"], row["recall"], row["F1"] = crisis_scores(flags[:, i], crisis)
                f1[key] = row["F1"]
                if name == "main":
                    panel_titles[(k, algorithm)] = f"{algorithm}: F1 {row['F1']:.2f}"
                    f1_text.append(f"k={k} {algorithm} {row['F1']:.3f}")
            rows.append(row)
        pd.DataFrame(rows).round(3).to_csv(os.path.join(out, "states_validation.csv"), index=False)

        pairs = []
        for k in K_VALUES:
            for algorithm in ALGORITHMS:
                for name in FEATURE_SETS:
                    if name != "main":
                        pairs.append((k, algorithm, f"main - {name}", ("main", k, algorithm), (name, k, algorithm)))
        differences = []
        for k, algorithm, name, key_a, key_b in pairs:
            row = {"k": k, "algorithm": algorithm, "difference": name}
            row["F1 difference"], row["2.5%"], row["97.5%"] = _difference(f1, boot, fitted, key_a, key_b)
            differences.append(row)
        pd.DataFrame(differences).to_csv(os.path.join(out, "states_f1_differences.csv"), index=False)

        seeds = []
        seed_repeats = []
        for k in K_VALUES:
            for algorithm in ALGORITHMS:
                repeats = []
                default = f1.get(("main", k, algorithm), np.nan)
                for repeat in range(SEED_REPEATS):
                    labels, _ = fit_labels(X, algorithm, k, repeat)
                    filled = len(np.unique(labels)) == k
                    if filled:
                        repeats.append(crisis_scores(order_labels(labels, mu) == k - 1, crisis)[2])
                    seed_repeats.append(
                        {
                            "k": k,
                            "algorithm": algorithm,
                            "repeat": repeat,
                            "empty state": not filled,
                            "F1": repeats[-1] if filled else np.nan,
                            "F1 default": default,
                        }
                    )
                row = {
                    "k": k,
                    "algorithm": algorithm,
                    "F1 default": default,
                    "repeats": SEED_REPEATS,
                    "repeats with an empty state": SEED_REPEATS - len(repeats),
                }
                row["F1 min"] = np.min(repeats) if repeats else np.nan
                row["F1 median"] = np.median(repeats) if repeats else np.nan
                row["F1 max"] = np.max(repeats) if repeats else np.nan
                seeds.append(row)
        pd.DataFrame(seeds).round(3).to_csv(os.path.join(out, "states_seed_sensitivity.csv"), index=False)
        pd.DataFrame(seed_repeats).to_csv(os.path.join(out, "states_seed_repeats.csv"), index=False)
        timeline_validation = (validation["VIX_close"].values, crisis, VIX_CRISIS)

    table = pd.DataFrame()
    table["Date"] = eigen["Date"]
    table["End_Date"] = eigen["End_Date"]
    table["mu"] = mu
    table["u"] = U[:, 0]
    table["v"] = U[:, 1]
    for k in K_VALUES:
        for algorithm in ALGORITHMS:
            labels = labelled[(k, algorithm)]
            table[f"{algorithm} k{k}"] = None if labels is None else [_state_names(k)[s] for s in labels]
    table.to_csv(os.path.join(out, "states_labels.csv"), index=False, date_format="%Y-%m-%d")
    main = labelled[(TRAJECTORY_K, TRAJECTORY_CELL)]
    mu_only = mu_labelled[(TRAJECTORY_K, TRAJECTORY_CELL)]
    names = _state_names(TRAJECTORY_K)
    reference = pd.DataFrame()
    reference["Date"] = eigen["Date"]
    reference["End_Date"] = eigen["End_Date"]
    reference["mu"] = mu
    reference[f"{TRAJECTORY_CELL} k{TRAJECTORY_K}"] = None if main is None else [names[s] for s in main]
    reference[f"mu-only {TRAJECTORY_CELL} k{TRAJECTORY_K}"] = None if mu_only is None else [names[s] for s in mu_only]
    reference.to_csv(os.path.join(out, "states_mu_only.csv"), index=False, date_format="%Y-%m-%d")

    measures = {"mu": mu, "Hm": eigen["Hm"].values, "Hgr": eigen["Hgr"].values}
    for name in PROFILE_MEASURES:
        measures[name] = metrics[name].values
    if validated:
        measures["VIX_close"] = validation["VIX_close"].values
    transitions = []
    residence = []
    profile = []
    matrices = {k: [] for k in K_VALUES}
    for k in K_VALUES:
        names = _state_names(k)
        for algorithm in ALGORITHMS:
            labels = labelled[(k, algorithm)]
            if labels is None:
                matrices[k].append((f"{algorithm} (skipped)", names, None))
                continue
            shares = {}
            for step in TRANSITION_STEPS:
                counts, shares[step] = transition_matrix(labels, k, step)
                for s in range(k):
                    for t in range(k):
                        transitions.append(
                            {
                                "k": k,
                                "algorithm": algorithm,
                                "step": step,
                                "from": names[s],
                                "to": names[t],
                                "count": counts[s, t],
                                "share": round(shares[step][s, t], 3),
                            }
                        )
            matrices[k].append((algorithm, names, shares))
            for s in range(k):
                member = labels == s
                row = {"k": k, "algorithm": algorithm, "state": names[s], "epochs": int(member.sum())}
                for measure, values in measures.items():
                    row[f"mean {measure}"] = values[member].mean()
                profile.append(row)
            for s, runs in enumerate(run_lengths(labels, k, 1)):
                for length in runs:
                    residence.append({"k": k, "algorithm": algorithm, "state": names[s], "days": length * shift})
    pd.DataFrame(transitions).to_csv(os.path.join(out, "states_transitions.csv"), index=False)
    residence = pd.DataFrame(residence)
    residence.to_csv(os.path.join(out, "states_residence.csv"), index=False)
    # unrounded, so Table 1 rounds once
    pd.DataFrame(profile).to_csv(os.path.join(out, "states_profile.csv"), index=False)

    steps = [(step, f"step {step}\n({max(M - step * shift, 0)}/{M} days shared)") for step in TRANSITION_STEPS]
    for k in K_VALUES:
        names = _state_names(k)
        grid = [(labelled[(k, algorithm)], panel_titles[(k, algorithm)]) for algorithm in ALGORITHMS]
        plots.states_grid(U, grid, names, title, os.path.join(out, f"states_grid_k{k}.png"))
        timeline = [(algorithm, labelled[(k, algorithm)]) for algorithm in ALGORITHMS]
        plots.states_timeline(
            eigen["End_Date"],
            timeline,
            names,
            timeline_validation,
            title,
            os.path.join(out, f"states_timeline_k{k}.png"),
        )
        plots.transition_heatmaps(
            matrices[k], steps, f"{title}, k = {k}", os.path.join(out, f"states_transitions_k{k}.png")
        )
        plots.residence_survival(
            residence[residence["k"] == k],
            ALGORITHMS,
            names,
            f"{title}, k = {k}",
            os.path.join(out, f"states_residence_k{k}.png"),
        )

    assert eigen["Date"].is_monotonic_increasing
    index = pd.Series(np.arange(n, dtype=float))
    half = n // 2
    drift = []
    for feature in MAIN_FEATURES:
        values = features[feature].reset_index(drop=True)
        sd = values.std(ddof=0)
        drift.append(
            {
                "kind": "feature",
                "feature": feature,
                "k": None,
                "algorithm": None,
                "state": None,
                "epochs": n,
                "Spearman with epoch index": values.corr(index, method="spearman"),
                "half shift (sd)": (values[half:].mean() - values[:half].mean()) / sd if sd > 0 else np.nan,
                "median date": None,
            }
        )
    for k in K_VALUES:
        for algorithm in ALGORITHMS:
            labels = labelled[(k, algorithm)]
            if labels is None:
                continue
            for s in range(k):
                member = labels == s
                chosen = eigen["Date"][member].reset_index(drop=True)
                spearman = pd.Series(member.astype(float)).corr(index, method="spearman")
                drift.append(
                    {
                        "kind": "state",
                        "feature": None,
                        "k": k,
                        "algorithm": algorithm,
                        "state": _state_names(k)[s],
                        "epochs": int(member.sum()),
                        "Spearman with epoch index": spearman,
                        "half shift (sd)": np.nan,
                        "median date": chosen[(len(chosen) - 1) // 2].strftime("%Y-%m-%d"),
                    }
                )
    pd.DataFrame(drift).round(3).to_csv(os.path.join(out, "states_drift.csv"), index=False)

    df_summary = pd.DataFrame()
    df_summary["quantity"] = list(summary.keys())
    df_summary["value"] = list(summary.values())
    df_summary.to_csv(os.path.join(out, "states_summary.csv"), index=False)
    if validated:
        print(title, "| F1:", "; ".join(f1_text), flush=True)
    print(title, "| skipped cells:", summary["skipped cells (a state has no epochs)"], flush=True)
    _update_compare()


# %%
if __name__ == "__main__":
    run("SP500", "1M")
