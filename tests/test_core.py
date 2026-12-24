"""Unit tests of the maths and the pipeline guards against known answers, on small inputs (seconds)."""

import json
import os
import sys
import tempfile
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import HMM_N_SEEDS, PCA_VARIANCE, VIX_CRISIS
from src import data, eigen, features, stats

# the mixture's K-means initialisation warns on Windows with MKL; harmless
warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")
RNG = np.random.default_rng(0)


def returns_table(values, start="2020-01-01"):
    table = pd.DataFrame()
    table["Date"] = pd.bdate_range(start, periods=len(values))
    for j in range(values.shape[1]):
        table[f"S{j}"] = values[:, j]
    return table


# ---------------------------------------------------------------- epochs and eigen-entropy


def test_epoch_starts():
    # starts 0, shift, ... of every full window, the one starting at n - M included
    assert data.epoch_starts(30, 10, 5) == [0, 5, 10, 15, 20]
    assert data.epoch_starts(29, 10, 5) == [0, 5, 10, 15]
    assert data.epoch_starts(10, 10, 5) == [0]
    assert data.epoch_starts(9, 10, 5) == []


def test_log_returns():
    prices = pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=3), "A": [1.0, np.e, np.e**3]})
    returns = data.log_returns(prices)
    assert np.allclose(returns["A"].values, [1.0, 2.0])
    prices.loc[1, "A"] = np.nan
    try:
        data.log_returns(prices)
    except ValueError:
        return
    raise AssertionError("a missing price must stop log_returns")


def test_eigen_entropy_uniform():
    # equal correlations give a uniform Perron vector of C o C, so H = ln N
    N, rho = 7, 0.4
    C = np.full((N, N), rho) + (1 - rho) * np.eye(N)
    assert np.isclose(eigen.eigen_entropy(C), np.log(N))


def test_eigen_entropy_rank_one():
    # Cm = lambda v v^T: Cm o Cm = lambda^2 (v o v)(v o v)^T, whose Perron vector is v o v, so Hm = -sum v^2 ln v^2
    v = RNG.normal(size=6)
    v /= np.linalg.norm(v)
    Cm = 3.0 * np.outer(v, v)
    p = v**2
    assert np.isclose(eigen.eigen_entropy(Cm), -np.sum(p * np.log(p)))
    assert np.isclose(eigen.eigen_entropy(-Cm), eigen.eigen_entropy(Cm))


def test_eigen_entropy_edge_cases():
    assert eigen.eigen_entropy(np.diag([1.0, 0.0])) == 0.0
    assert eigen.eigen_entropy(np.diag([0.0, 2.0, 0.0])) == 0.0
    block = np.zeros((3, 3))
    block[:2, :2] = 0.5
    assert np.isclose(eigen.eigen_entropy(block), np.log(2))
    for case, matrix in [
        ("degenerate top", np.eye(2)),
        ("missing value", np.array([[1.0, np.nan], [np.nan, 1.0]])),
        ("infinite value", np.array([[1.0, np.inf], [np.inf, 1.0]])),
    ]:
        try:
            eigen.eigen_entropy(matrix)
            raise AssertionError(f"accepted: {case}")
        except ValueError:
            pass
    # the element-wise square is non-negative, so its top vector has one sign; eigh may return it with either sign
    C = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, 0.5], [0.2, 0.5, 1.0]])
    assert np.isfinite(eigen.eigen_entropy(C)) and eigen.eigen_entropy(C) < np.log(3)


def test_market_group_split():
    C = np.corrcoef(RNG.normal(size=(40, 8)), rowvar=False)
    Cm, Cgr = eigen.market_group_split(C)
    values, vectors = np.linalg.eigh(C)
    assert np.allclose(Cm + Cgr, C, atol=1e-12)
    assert np.linalg.matrix_rank(Cm) == 1
    assert np.isclose(np.trace(Cm), values.max())
    assert np.allclose(Cgr @ vectors[:, np.argmax(values)], 0, atol=1e-12)


def test_eigen_entropy_epochs():
    returns = returns_table(RNG.normal(size=(60, 5)))
    table = eigen.eigen_entropy_epochs(returns, 22, 5)
    starts = data.epoch_starts(len(returns), 22, 5)
    assert len(table) == len(starts)
    for row, i in enumerate(starts):
        C = np.corrcoef(returns.iloc[i : i + 22, 1:].values, rowvar=False)
        off = C[~np.eye(5, dtype=bool)]
        assert table["Date"].iloc[row] == returns["Date"].iloc[i]
        assert table["End_Date"].iloc[row] == returns["Date"].iloc[i + 21]
        assert np.isclose(table["mu"].iloc[row], off.mean())
        assert np.isclose(table["H"].iloc[row], eigen.eigen_entropy(C))
    assert np.allclose(table["x"], np.abs(table["H"] - table["Hm"]))
    assert np.allclose(table["y"], np.abs(table["H"] - table["Hgr"]))


def test_phase_coordinates():
    table = pd.DataFrame({"x": [1e-3, 0.0], "y": [10.0, 1e-2]})
    U = eigen.phase_coordinates(table)
    assert np.allclose(U, [[-3, 1], [-8, -2]])


def test_validation_table():
    days = pd.bdate_range("2020-01-01", periods=4)
    vix = pd.DataFrame({"Date": days, "Close": [10.0, VIX_CRISIS, VIX_CRISIS + 1, 50.0]})
    epochs = pd.DataFrame({"Date": days[:3], "End_Date": days[1:]})
    table = data.validation_table(epochs, vix)
    assert list(table["VIX_crisis"]) == [False, True, True]
    epochs.loc[2, "End_Date"] = days[3] + pd.Timedelta(days=1)
    try:
        data.validation_table(epochs, vix)
    except RuntimeError:
        return
    raise AssertionError("a missing VIX close must stop")


# ---------------------------------------------------------------- features


def test_network_entropy_star():
    # a star of 5 nodes: P(1) = 4/5, P(4) = 1/5, <k> = 8/5, so q(0) = q(3) = 1/2 and the entropy is ln 2
    assert np.isclose(features.network_entropy(nx.star_graph(4)), np.log(2))


def test_communication_efficiency_path():
    # a path a - b - c with unit weights: 1/d over the ordered pairs sums to 2 (1 + 1 + 1/2), over N(N - 1) = 6
    G = nx.Graph()
    G.add_edge("a", "b", weight=1.0)
    G.add_edge("b", "c", weight=1.0)
    assert np.isclose(features.communication_efficiency(G), 5 / 6)


def test_forman_ricci():
    # one isolated edge: w (2 / w) = 2; a unit triangle: each edge 2 - 1 - 1 = 0
    G = nx.Graph()
    G.add_edge("a", "b", weight=0.5)
    assert np.isclose(features.forman_ricci(G), 2.0)
    T = nx.Graph()
    for u, v in [("a", "b"), ("b", "c"), ("a", "c")]:
        T.add_edge(u, v, weight=1.0)
    assert np.isclose(features.forman_ricci(T), 0.0)


def loop_communication_efficiency(G):
    dist = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    total = 0.0
    for u in G.nodes():
        for v in G.nodes():
            d = dist[u].get(v)
            if u != v and d is not None and d != 0:
                total += 1 / d
    N = G.number_of_nodes()
    return total / (N * (N - 1))


def loop_forman_ricci(G):
    values = []
    for u, v in G.edges():
        w = G[u][v]["weight"]
        if w <= features.EPS:
            continue
        curvature = 2 / w
        for a, b in [(u, v), (v, u)]:
            for k in G.neighbors(a):
                if k != b and G[a][k]["weight"] > features.EPS:
                    curvature -= 1 / np.sqrt(w * G[a][k]["weight"])
        values.append(curvature * w)
    return np.mean(values) if values else np.nan


def test_vectorised_features_match_loops():
    # the vectorised versions are the run's hot spots: they must give the plain loops' answers
    graphs = []
    for seed in range(5):
        C = np.corrcoef(np.random.default_rng(seed).normal(size=(40, 30)), rowvar=False)
        D = np.sqrt(2 * (1 - C))
        graphs.append(features.mst_threshold_graph(C, D, [f"s{i}" for i in range(30)], 0.3))
    G = nx.Graph()
    G.add_edge("a", "b", weight=0.4)
    G.add_edge("b", "c", weight=0.0)
    G.add_edge("c", "a", weight=1.3)
    G.add_edge("d", "e", weight=0.7)
    graphs.append(G)
    for G in graphs:
        assert np.isclose(features.communication_efficiency(G), loop_communication_efficiency(G), rtol=1e-12)
        assert np.isclose(features.forman_ricci(G), loop_forman_ricci(G), rtol=1e-12)


def test_mst_threshold_graph():
    C = np.array([[1.0, 0.9, 0.7, 0.1], [0.9, 1.0, 0.68, 0.2], [0.7, 0.68, 1.0, 0.3], [0.1, 0.2, 0.3, 1.0]])
    D = np.sqrt(2 * (1 - C))
    G = features.mst_threshold_graph(C, D, ["a", "b", "c", "d"], 0.65)
    # tree: a-b (0.9), a-c (0.7), c-d (0.3); threshold adds b-c (0.68)
    assert {frozenset(e) for e in G.edges()} == {frozenset(e) for e in [("a", "b"), ("a", "c"), ("c", "d"), ("b", "c")]}
    assert np.isclose(G["b"]["c"]["weight"], D[1, 2])


def test_persistence():
    # H0 bars of three points on a line at 0, 1, 3: deaths 1 and 2 (the tree edges); entropy of the lengths
    points = np.array([0.0, 1.0, 3.0])
    D = np.abs(points[:, None] - points[None, :])
    b, d = features.finite_bars(D)
    assert np.allclose(np.sort(d - b), [1.0, 2.0])
    p = np.array([1.0, 2.0]) / 3
    assert np.isclose(features.persistent_entropy(b, d), -np.sum(p * np.log(p)))
    # equal bars: entropy ln n; no bar: 0
    assert np.isclose(features.persistent_entropy(np.zeros(4), np.ones(4)), np.log(4))
    assert features.persistent_entropy(np.array([]), np.array([])) == 0.0


def test_landscape_norms():
    # one bar (0, 2): the first landscape is a tent of height 1, so L1 = 1 and L2 = sqrt(2/3)
    L1, L2 = features.landscape_norms(np.array([0.0]), np.array([2.0]))
    assert abs(L1 - 1.0) < 1e-4 and abs(L2 - np.sqrt(2 / 3)) < 1e-4


def test_h0_bars_are_the_spanning_tree():
    # on a correlation distance the H0 deaths are the minimum spanning tree's edge lengths, so the persistent entropy is
    # the entropy of those lengths and both landscape norms follow from the longest: L1 = d^2 / 4, L2 = sqrt(d^3 / 12)
    C = np.corrcoef(RNG.normal(size=(30, 12)), rowvar=False)
    D = np.sqrt(2 * (1 - C))
    np.fill_diagonal(D, 0)
    edges = np.sort(minimum_spanning_tree(D).data)
    b, d = features.finite_bars(D)
    assert np.allclose(np.sort(d), edges, atol=1e-6) and np.all(b == 0)
    p = edges / edges.sum()
    assert np.isclose(features.persistent_entropy(b, d), -np.sum(p * np.log(p)), atol=1e-6)
    L1, L2 = features.landscape_norms(b, d)
    assert np.isclose(L1, edges[-1] ** 2 / 4, rtol=1e-4) and np.isclose(L2, np.sqrt(edges[-1] ** 3 / 12), rtol=1e-4)


def test_index_returns_window():
    # Index_Returns is the log return of the mean price over the epoch's last shift days, ending on its End_Date: no
    # day after the window enters
    days = pd.bdate_range("2021-01-04", periods=80)
    prices = pd.DataFrame({"Date": days})
    for j in range(3):
        prices[f"S{j}"] = 50.0 * (j + 1) * np.exp(np.cumsum(RNG.normal(0, 0.01, size=len(days))))
    with warnings.catch_warnings():
        # GARCH on a dozen epochs warns about its scale and convergence; only the index returns are checked here
        warnings.simplefilter("ignore")
        table = features.feature_table(prices, 22, 5, 0.65)
    epochs = eigen.eigen_entropy_epochs(data.log_returns(prices), 22, 5)
    index = prices.iloc[:, 1:].mean(axis=1).values
    end = days.get_indexer(epochs["End_Date"])
    assert (table["Date"].values == epochs["Date"].values).all()
    assert np.allclose(table["Index_Returns"].values, np.log(index[end]) - np.log(index[end - 5]))


def test_markowitz_risk():
    # two uncorrelated assets: the minimum variance is ab / (a + b), with w = (b, a) / (a + b)
    returns = returns_table(RNG.normal(size=(500, 2)) * [0.01, 0.02])
    Sigma = np.cov(returns.iloc[:, 1:].values, rowvar=False)
    inverse = np.linalg.inv(Sigma)
    w = inverse.sum(axis=1) / inverse.sum()
    assert (w > 0).all()
    expected = np.sqrt(w @ Sigma @ w)
    assert abs(features.markowitz_risk(returns) - expected) <= 1e-3 * expected


# ---------------------------------------------------------------- statistics


def test_circular_block_indices():
    n, block = 23, 5
    idx = stats.circular_block_indices(n, block, np.random.default_rng(1))
    assert len(idx) == n and idx.min() >= 0 and idx.max() < n
    for start in range(0, n, block):
        chunk = idx[start : start + block]
        assert np.all(np.diff(chunk) % n == 1)


def test_residence_curve():
    from src import plots

    for days in ([], [5], [5, 5], [15, 5, 10], [15, 5, 10, 5, 15]):
        x, y = plots.residence_curve(days)
        if not days:
            assert len(x) == len(y) == 0
            continue
        assert x[0] == 0 and x[-1] == max(days) and np.all(np.diff(x) > 0)
        for d in range(max(days) + 1):
            assert y[np.searchsorted(x, d)] == np.mean(np.array(days) >= d)


def test_transitions_and_runs():
    labels = np.array([0, 0, 1, 1, 1, 0])
    counts, shares = stats.transition_matrix(labels, 2, 1)
    assert counts.tolist() == [[1, 1], [1, 2]]
    assert np.allclose(shares, [[0.5, 0.5], [1 / 3, 2 / 3]])
    assert stats.run_lengths(labels, 2, 1) == [[2, 1], [3]]
    # step 2 thins to 0, 1, 1: runs of 1 and 2 thinned epochs, 2 and 4 epochs
    assert stats.run_lengths(labels, 2, 2) == [[2], [4]]


def test_state_bootstrap():
    codes = np.full(30, 2)
    out = stats.state_bootstrap(codes, codes[:-5], codes[5:], 2, 5, 20)
    assert out.shape == (20, 2) and np.all(out == 1)
    out = stats.state_bootstrap(np.zeros(30, dtype=int), np.zeros(25, dtype=int), np.zeros(25, dtype=int), 2, 5, 20)
    assert np.all(out[:, 0] == 0) and np.all(np.isnan(out[:, 1]))


def test_order_labels():
    labels = np.array([2, 2, 0, 0, 1, 1])
    mu = np.array([0.1, 0.2, 0.5, 0.6, 0.3, 0.35])
    assert stats.order_labels(labels, mu).tolist() == [0, 0, 2, 2, 1, 1]


def test_paired_ratio_bootstrap():
    rng = np.random.default_rng(3)
    x = rng.integers(0, 2, 50).astype(float)
    boot = stats.paired_ratio_bootstrap(np.column_stack([x, x]), np.ones((50, 2)), 7, 200)
    assert np.array_equal(boot[:, 0], boot[:, 1])
    assert np.array_equal(boot, stats.paired_ratio_bootstrap(np.column_stack([x, x]), np.ones((50, 2)), 7, 200))
    boot = stats.paired_ratio_bootstrap(np.zeros((6, 2)), np.column_stack([np.zeros(6), np.ones(6)]), 2, 10)
    assert np.isnan(boot[:, 0]).all() and (boot[:, 1] == 0).all()
    # S1 for 10 epochs then S3 for 10: no S3 -> S1 pair at step 1, so none in any resample of the pairs ...
    codes = np.array([0] * 10 + [2] * 10)
    back = ((codes[:-1] == 2) & (codes[1:] == 0)).astype(float)
    boot = stats.paired_ratio_bootstrap(np.column_stack([back, back]), np.ones((19, 2)), 4, 100)
    assert (boot == 0).all()
    # resampling the epochs and pairing them afterwards would invent S3 -> S1 moves at the joins
    invented = 0
    for seed in range(100):
        idx = stats.circular_block_indices(20, 4, np.random.default_rng(seed))
        resampled = codes[idx]
        invented += int(np.sum((resampled[:-1] == 2) & (resampled[1:] == 0)))
    assert invented > 0 and not np.any((codes[:-1] == 2) & (codes[1:] == 0))


def test_benchmark_interval_notes():
    from config import BENCHMARK_MIN_COUNT
    from stages import trajectories

    rng = np.random.default_rng(5)
    boot = rng.uniform(0.4, 0.6, size=(100, 2))
    row = trajectories._benchmark_row("stay", 1, "S3", [30, 28], [60, 60], boot)
    assert row["note"] == "" and row["valid resamples"] == 100 and row["2.5%"] < row["97.5%"]
    row = trajectories._benchmark_row("stay", 1, "S3", [3, 2], [BENCHMARK_MIN_COUNT - 1, 60], boot)
    assert row["note"] == "uninformative: sparse"
    holed = boot.copy()
    holed[:10, 1] = np.nan
    row = trajectories._benchmark_row("stay", 1, "S3", [30, 28], [60, 60], holed)
    assert row["valid resamples"] == 90 and row["note"] == "uninformative: unstable"
    row = trajectories._benchmark_row("stay", 1, "S3", [30, 28], [60, 60], np.full((100, 2), 0.5))
    assert row["note"] == "uninformative: no width" and row["2.5%"] == row["97.5%"] == 0


def benchmark_toy():
    from config import TRAJECTORY_CELL, TRAJECTORY_K

    main = [0, 0, 1, 2, 2, 1, 0, 0, 2, 1, 0, 0]
    mu_only = [0, 0, 1, 2, 2, 2, 0, 0, 1, 1, 0, 0]
    episode = [
        "normal 1",
        "normal 1",
        "crisis A",
        "crisis A",
        "crisis A",
        "recovery A",
        "recovery A",
        "crisis B",
        "crisis B",
        "recovery A",
        "recovery A",
        "normal 2",
    ]
    epochs = pd.DataFrame()
    epochs["Date"] = pd.bdate_range("2020-01-01", periods=12, freq="W")
    epochs["End_Date"] = epochs["Date"] + pd.Timedelta(days=30)
    epochs["condition"] = [name.split()[0] for name in episode]
    epochs["episode"] = episode
    reference = pd.DataFrame()
    reference["Date"] = epochs["Date"]
    reference["End_Date"] = epochs["End_Date"]
    reference["mu"] = np.arange(12) / 20
    names = [f"S{s + 1}" for s in range(TRAJECTORY_K)]
    reference[f"{TRAJECTORY_CELL} k{TRAJECTORY_K}"] = [names[s] for s in main]
    reference[f"mu-only {TRAJECTORY_CELL} k{TRAJECTORY_K}"] = [names[s] for s in mu_only]
    return epochs, reference, np.array(main), np.array(mu_only)


def test_benchmark_tables():
    from stages import trajectories

    epochs, reference, main, mu_only = benchmark_toy()
    summary, transitions, runs, conditions, episodes, sensitivity = trajectories._benchmark(epochs, reference, "1M")
    gmm, binned = trajectories.METHODS
    sizes = summary[summary["measure"] == "epochs"]
    assert sizes["state"].tolist() == ["S1", "S2", "S3"]
    assert sizes[f"value {gmm}"].tolist() == np.bincount(main).tolist()
    assert sizes[f"value {binned}"].tolist() == np.bincount(mu_only).tolist() and sizes["2.5%"].isna().all()
    for step in [1, 5]:
        here = transitions[(transitions["method"] == gmm) & (transitions["step"] == step)]
        expected = np.zeros((3, 3), dtype=int)
        for t in range(12 - step):
            expected[main[t], main[t + step]] += 1
        assert here["count"].tolist() == expected.ravel().tolist() and here["count"].sum() == 12 - step
        row = summary[(summary["measure"] == "persistence") & (summary["step"] == step)].iloc[0]
        assert row[f"numerator {gmm}"] == np.trace(expected) and row[f"denominator {gmm}"] == 12 - step
    # S3 starts the step-5 pairs of epochs 3 and 4 in the main cell, and only 3 -> 8 stays
    row = summary[(summary["measure"] == "stay") & (summary["step"] == 5) & (summary["state"] == "S3")].iloc[0]
    assert row[f"denominator {gmm}"] == 2 and row[f"numerator {gmm}"] == 1
    row = trajectories._benchmark_row("stay", 5, "S3", [0, 1], [0, 2])
    assert np.isnan(row[f"value {gmm}"]) and row[f"value {binned}"] == 0.5 and np.isnan(row["difference"])
    days = runs[(runs["method"] == gmm) & (runs["state"] == "S1")]
    assert days["days"].tolist() == [10, 10, 10] and days["boundary"].fillna("").tolist() == ["first", "", "last"]
    # crisis epochs 2, 3, 4, 7, 8: P(S3 | crisis) over crisis epochs, P(crisis | S3) over S3 epochs
    row = summary[summary["measure"] == "P(S3 | crisis)"].iloc[0]
    assert row[f"numerator {gmm}"] == 3 and row[f"denominator {gmm}"] == 5
    assert row[f"numerator {binned}"] == 2 and row[f"denominator {binned}"] == 5
    row = summary[summary["measure"] == "P(crisis | S3)"].iloc[0]
    assert row[f"value {gmm}"] == 1.0 and row[f"value {binned}"] == 2 / 3
    assert conditions.groupby("method")["epochs S3"].sum().tolist() == [3, 3]
    # recovery A has two segments; its end is the last epoch of the last one (epoch 10): S1 in both
    recovery = episodes[episodes["episode"] == "recovery A"].iloc[0]
    assert recovery["segments"] == 2 and recovery["epochs"] == 4
    assert recovery[f"end state {gmm}"] == "S1" and recovery[f"end state {binned}"] == "S1"
    assert recovery[f"reaches S3 {binned}"] and not recovery[f"reaches S3 {gmm}"]
    assert sensitivity["crisis left out"].tolist() == ["crisis A", "crisis B"]
    assert sensitivity["crisis epochs"].tolist() == [2, 3]


def test_benchmark_identical_and_alignment():
    from stages import trajectories

    epochs, reference, main, mu_only = benchmark_toy()
    gmm, binned = trajectories.METHODS
    reference[binned] = reference[gmm]
    summary = trajectories._benchmark(epochs, reference, "1M")[0]
    defined = summary["difference"].notna()
    assert defined.any() and (summary.loc[defined, "difference"] == 0).all()
    bounds = summary[["2.5%", "97.5%"]].values
    assert (bounds[np.isfinite(bounds)] == 0).all()


def test_benchmark_without_named_episodes():
    from stages import trajectories

    epochs, reference, main, mu_only = benchmark_toy()
    epochs["condition"] = "normal"
    epochs["episode"] = "normal 1"
    tables = trajectories._benchmark(epochs, reference, "1M")
    episodes, sensitivity = tables[4], tables[5]
    assert len(episodes) == 0 and "end state " + trajectories.METHODS[0] in episodes.columns
    assert len(sensitivity) == 0 and "difference" in sensitivity.columns
    assert not tables[0]["measure"].str.startswith("named").any()
    with tempfile.TemporaryDirectory() as folder:
        for name, table in [("episodes.csv", episodes), ("sensitivity.csv", sensitivity)]:
            table.to_csv(os.path.join(folder, name), index=False)
            assert list(pd.read_csv(os.path.join(folder, name)).columns) == list(table.columns)


def reference_files(folder, main, mu, mu_only=None, dates=None):
    from stages import trajectories

    gmm, binned = trajectories.METHODS
    if mu_only is None:
        mu_only = list(main)
    labels = pd.DataFrame()
    labels["Date"] = pd.bdate_range("2017-10-05", periods=len(main)) if dates is None else dates
    labels["End_Date"] = labels["Date"] + pd.Timedelta(days=96)
    labels["mu"] = mu
    labels[gmm] = main
    reference = labels.copy()
    reference[binned] = mu_only
    labels.to_csv(os.path.join(folder, "states_labels.csv"), index=False, date_format="%Y-%m-%d")
    reference.to_csv(os.path.join(folder, "states_mu_only.csv"), index=False, date_format="%Y-%m-%d")
    return pd.read_csv(
        os.path.join(folder, "states_labels.csv"), parse_dates=["Date", "End_Date"], float_precision="round_trip"
    )


def test_reference_checked():
    from stages import trajectories

    gmm, binned = trajectories.METHODS
    mu = [0.1 / 3, 0.2 / 3, 0.3 / 3, 0.7 / 3, 0.25 / 3, 0.05 / 3]
    main = ["S1", "S2", "S3", "S3", "S2", "S1"]
    with tempfile.TemporaryDirectory() as folder:
        labels = reference_files(folder, main, mu)
        reference = trajectories._reference(labels, folder)
        assert reference[binned].tolist() == ["S1", "S2", "S3", "S3", "S2", "S1"]
        assert reference["mu"].tolist() == mu, "mu must survive the round trip unrounded"
        other = ["S1", "S1", "S2", "S3", "S2", "S1"]
        labels = reference_files(folder, main, mu, mu_only=other)
        assert trajectories._reference(labels, folder)[binned].tolist() == other
        labels = reference_files(folder, [None] * 6, mu, mu_only=[None] * 6)
        assert trajectories._reference(labels, folder)[binned].isna().all()
        labels = reference_files(folder, main, mu, mu_only=[None] * 6)
        assert trajectories._reference(labels, folder)[binned].isna().all()
        bad = [
            ("reversed S1/S3", dict(main=["S1", "S2", "S3"], mu=[0.1, 0.2, 0.3], mu_only=["S3", "S2", "S1"])),
            ("not numbered by mean mu", dict(main=main, mu=mu, mu_only=["S1", "S1", "S1", "S3", "S2", "S2"])),
            ("partial blank", dict(main=main, mu=mu, mu_only=["S1", "S2", "S3", "S3", "S2", None])),
            ("partial blank main", dict(main=main[:5] + [None], mu=mu)),
            ("unknown state", dict(main=main, mu=mu, mu_only=["S1", "S2", "S3", "S3", "S2", "S4"])),
            ("missing state", dict(main=["S1", "S1", "S3"], mu=[0.1, 0.2, 0.3])),
            ("non-finite mu", dict(main=main, mu=mu[:5] + [np.nan])),
            (
                "duplicate dates",
                dict(
                    main=["S1", "S2", "S3"],
                    mu=[0.1, 0.2, 0.3],
                    dates=pd.to_datetime(["2018-01-02", "2018-01-02", "2018-01-03"]),
                ),
            ),
            (
                "dates out of order",
                dict(
                    main=["S1", "S2", "S3"],
                    mu=[0.1, 0.2, 0.3],
                    dates=pd.to_datetime(["2018-01-03", "2018-01-02", "2018-01-04"]),
                ),
            ),
        ]
        for case, arguments in bad:
            labels = reference_files(folder, **arguments)
            try:
                trajectories._reference(labels, folder)
                raise AssertionError(f"accepted: {case}")
            except RuntimeError:
                pass
        for column, change in [
            ("End_Date", lambda x: x + pd.Timedelta(days=1)),
            ("mu", lambda x: x + 1e-15),
            (gmm, lambda x: x.replace({"S1": "S2", "S2": "S1"})),
        ]:
            labels = reference_files(folder, main, mu)
            labels[column] = change(labels[column])
            try:
                trajectories._reference(labels, folder)
                raise AssertionError(f"accepted a changed {column}")
            except RuntimeError:
                pass


def test_same_epochs_and_new_year_window():
    starts = pd.Series(pd.to_datetime(["2017-07-05", "2017-07-26", "2017-08-16", "2017-10-05"]))
    ends = pd.Series(pd.to_datetime(["2017-10-04", "2017-10-25", "2017-11-15", "2018-01-09"]))
    blocks = stats.walk_forward_blocks(starts, ends, 2018)
    assert len(blocks) == 1 and blocks[0][1].tolist() == [3] and blocks[0][0].tolist() == [0]
    eigen_table = pd.DataFrame({"Date": starts, "End_Date": ends})
    stats.same_epochs(eigen_table.copy(), eigen_table, "copy")
    stats.same_epochs(eigen_table[["Date"]], eigen_table, "Date only")
    for case, table in [
        ("End_Date shifted", eigen_table.assign(End_Date=ends + pd.Timedelta(days=1))),
        ("shorter", eigen_table.iloc[:3]),
        ("no dates", eigen_table[[]]),
        ("reversed", eigen_table.iloc[::-1].reset_index(drop=True)),
    ]:
        try:
            stats.same_epochs(table, eigen_table if case != "reversed" else table, case)
            raise AssertionError(f"accepted: {case}")
        except ValueError:
            pass
    import matplotlib.pyplot as plt

    from src import plots

    with tempfile.TemporaryDirectory() as folder:
        captured = {}
        save = plots.save
        plots.save = lambda fig, path: captured.update(fig=fig)
        try:
            plots.states_timeline(
                ends, [("cell", np.array([0, 1, 2, 2]))], ["S1", "S2", "S3"], None, "t", os.path.join(folder, "t.png")
            )
        finally:
            plots.save = save
        ax = captured["fig"].axes[0]
        assert ax.get_xlabel() == "Epoch end date"
        assert ax.collections[0].get_coordinates()[0, 0, 0] == plots.mdates.date2num(ends.iloc[0])
        plt.close(captured["fig"])


def test_principal_components():
    X = RNG.normal(size=(200, 6)) @ RNG.normal(size=(6, 6))
    Z = stats.zscore(X)
    kept = stats.principal_components(X)
    assert kept.var(axis=0).sum() / Z.var(axis=0).sum() >= PCA_VARIANCE - 1e-9


def test_seed_repeats_differ_from_default():
    X = np.concatenate([RNG.normal(0, 1, size=(60, 2)), RNG.normal(4, 1, size=(60, 2))])
    _, default = stats.fit_model(X, "hmm", 2)
    _, repeat = stats.fit_model(X, "hmm", 2, repeat=0)
    assert 0 <= default["hmm seed kept"] < HMM_N_SEEDS
    assert HMM_N_SEEDS <= repeat["hmm seed kept"] < 2 * HMM_N_SEEDS


def test_walk_forward_blocks():
    days = pd.bdate_range("2015-01-01", "2021-06-30")
    starts = pd.Series(days[0 : len(days) - 22 : 5])
    ends = pd.Series(days[21 : len(days) - 1 : 5][: len(starts)])
    blocks = stats.walk_forward_blocks(starts, ends, 2018)
    assert [ends[test].dt.year.unique().tolist() for _, test in blocks] == [[2018], [2019], [2020], [2021]]
    for train, test in blocks:
        assert ends[train].max() < starts[test].min()
        assert (train == np.arange(len(train))).all()
    covered = np.concatenate([test for _, test in blocks])
    assert (covered == np.flatnonzero(ends.dt.year >= 2018)).all()
    train, test = stats.split_block(starts, ends, "2018-01-01")
    assert (test == covered).all() and (train == blocks[0][0]).all()


def test_garch_refit_uses_training_only():
    returns = np.random.default_rng(1).normal(0, 0.01, 400)
    vol, converged = stats.garch_volatility(returns, 300)
    planted = returns.copy()
    planted[300:] *= 5
    vol2, _ = stats.garch_volatility(planted, 300)
    assert isinstance(converged, bool) and len(vol) == 400
    fit = features.arch_model(returns[:300], vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
    assert np.allclose(vol[:300], fit.conditional_volatility)
    assert np.allclose(vol[:301], vol2[:301])
    assert not np.allclose(vol[350:], vol2[350:])


def test_fit_out_of_sample_order():
    rng = np.random.default_rng(2)
    centres = np.array([[0, 0], [5, 5], [10, 0]])
    labels = np.repeat([2, 0, 1], 50)
    train = centres[labels] + rng.normal(0, 0.3, (150, 2))
    mu = labels + rng.normal(0, 0.01, 150)
    codes_train, codes_test = stats.fit_out_of_sample(train, train[::7], mu, 3)
    assert (codes_train == labels).all()
    assert (codes_test == labels[::7]).all()
    two = np.repeat([[0.0, 0.0], [1.0, 1.0]], 50, axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Number of distinct clusters")
        assert stats.fit_out_of_sample(two, two[:3], two[:, 0], 3) is None


def test_fit_scaling():
    mu = np.linspace(0.1, 0.7, 50)
    alpha, beta, r2 = stats.fit_scaling(mu, 0.3 * np.exp(-4.0 * mu))
    assert np.isclose(alpha, 0.3) and np.isclose(beta, 4.0) and np.isclose(r2, 1.0)


def test_phase_score():
    U = np.concatenate([RNG.normal([0, 0], 0.1, size=(50, 2)), RNG.normal([5, 5], 0.1, size=(50, 2))])
    codes = np.repeat([0, 1], 50)
    means, covs, shares = stats.state_gaussians(U, codes, 2)
    P, score = stats.phase_score(means, means, covs, shares)
    assert np.allclose(P.sum(axis=1), 1)
    assert score[0] < 1e-6 and score[1] > 1 - 1e-6


def test_granger():
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    y = np.concatenate([[0.0], 0.9 * x[:-1]]) + 0.1 * rng.normal(size=300)
    F, p, n = stats.granger_test(x, y, 2)
    assert p < 1e-12 and n == 298
    assert stats.granger_test(y, x, 2)[1] > 0.01
    assert np.isclose(stats.granger_test(np.ones(300), y, 1)[0], 0, atol=1e-8)


def test_market_conditions():
    # flat 300 days, a 30% rise over 260 days to a peak, a 20% fall over 40 days, then back above the peak
    close = np.concatenate(
        [np.full(300, 100.0), np.linspace(100, 130, 260), np.linspace(130, 104, 41)[1:], np.linspace(104, 140, 100)[1:]]
    )
    dates = pd.bdate_range("2001-01-02", periods=len(close))
    condition, tag, crises = stats.market_conditions(dates, close)
    peak, trough = 559, 599
    regained = peak + 1 + int(np.argmax(close[peak + 1 :] >= close[peak]))
    assert len(crises) == 1 and np.isclose(crises["drawdown"].iloc[0], 0.2)
    assert (condition[peak : trough + 1] == "crisis").all()
    assert (condition[trough + 1 : regained] == "recovery").all()
    assert condition[regained] == "normal"
    # the 12 months before the peak rose more than BUBBLE_RISE: a bubble that ends the day before the peak
    first = dates.searchsorted(dates[peak] - pd.DateOffset(months=12))
    assert (condition[first:peak] == "bubble").all() and condition[first - 1] == "normal"


def test_nested_crisis():
    # a 40% fall, a rebound to a high below the old peak, a 20% fall from that high, then back above the old peak:
    # the second fall is a crisis nested in the first one's recovery, with its own recovery and no bubble
    close = np.concatenate(
        [
            np.full(10, 100.0),
            np.linspace(100, 60, 41)[1:],
            np.linspace(60, 90, 61)[1:],
            np.linspace(90, 72, 31)[1:],
            np.linspace(72, 110, 101)[1:],
        ]
    )
    dates = pd.bdate_range("2001-01-02", periods=len(close))
    condition, tag, crises = stats.market_conditions(dates, close)
    high = 109  # the rebound high of 90
    trough = high + 30
    back = trough + 1 + int(np.argmax(close[trough + 1 :] >= 90))
    assert len(crises) == 2 and crises["inside"].iloc[0] == "" and crises["inside"].iloc[1] == crises["crisis"].iloc[0]
    assert np.isclose(crises["drawdown"].iloc[1], 0.2) and pd.isna(crises["bubble start"].iloc[1])
    assert (condition[high : trough + 1] == "crisis").all()
    assert (condition[trough + 1 : back] == "recovery").all() and (
        tag[trough + 1 : back] == crises["crisis"].iloc[1]
    ).all()
    assert condition[back] == "recovery" and tag[back] == crises["crisis"].iloc[0]


def test_open_drawdown():
    # a 30% fall whose peak is not regained by the end of the sample: no regain date, a recovery to the last day, and
    # no bubble, because the 12 months before the peak are not in the sample
    close = np.concatenate([np.full(10, 100.0), np.linspace(100, 70, 31)[1:], np.linspace(70, 90, 21)[1:]])
    dates = pd.bdate_range("2001-01-02", periods=len(close))
    condition, tag, crises = stats.market_conditions(dates, close)
    assert len(crises) == 1 and pd.isna(crises["regained"].iloc[0]) and pd.isna(crises["bubble start"].iloc[0])
    assert (condition[9:40] == "crisis").all() and (condition[40:] == "recovery").all() and condition[8] == "normal"


def test_choose_k():
    assert stats.choose_k(np.array([50.0, 8.0, 0.0, 3.0])) == 2
    assert stats.choose_k(np.array([30.0, 20.0, 0.0])) == 3


def test_subsystem_transitions_within_runs():
    from stages import subsystem

    states = ["S3"] * 7 + ["S1"] * 3 + ["S1"] * 7
    table = pd.DataFrame(
        {
            "condition": ["crisis"] * 7 + ["recovery"] * 3 + ["crisis"] * 7,
            "episode": ["crisis A"] * 7 + ["recovery A"] * 3 + ["crisis B"] * 7,
        }
    )
    for name in [subsystem.SUBSYSTEM, subsystem.SUBSYSTEM_MARKET]:
        table[f"{name} mu"] = 0.5
        table[f"{name} state"] = states
    shares = subsystem._shares(table)
    crisis = shares[(shares["condition"] == "crisis") & (shares["market"] == subsystem.SUBSYSTEM)].iloc[0]
    assert crisis["epochs"] == 14 and crisis["S3 -> S3"] == 1.0 and crisis["S3 -> S1"] == 0.0
    assert crisis["S1 -> S1"] == 1.0


def test_epoch_conditions():
    close = np.concatenate(
        [np.full(300, 100.0), np.linspace(100, 130, 260), np.linspace(130, 104, 41)[1:], np.linspace(104, 140, 100)[1:]]
    )
    dates = pd.bdate_range("2001-01-02", periods=len(close))
    first = dates.searchsorted(dates[559] - pd.DateOffset(months=12))  # the first bubble day
    original = stats.load_index
    stats.load_index = lambda: (pd.Series(dates), close)
    try:
        # windows of 22 days: 10 crisis days; 1 crisis day; 11 normal and 11 bubble days; 10 normal and 12 bubble days
        starts = pd.Series([dates[559 - 12], dates[559 - 21], dates[first - 11], dates[first - 10]])
        ends = pd.Series([dates[559 + 9], dates[559], dates[first + 10], dates[first + 11]])
        table = stats.epoch_conditions(starts, ends)
    finally:
        stats.load_index = original
    assert list(table["condition"]) == ["crisis", "crisis", "unclassified", "bubble"]


def test_load_index():
    original = data.RAW_DIR
    with tempfile.TemporaryDirectory() as folder:
        pd.DataFrame({"Date": ["03-01-1995"], "Close": [2.0]}).to_csv(
            os.path.join(folder, data.INDEX_FILE), index=False
        )
        data.RAW_DIR = folder
        try:
            dates, close = data.load_index()
            assert dates[0] == pd.Timestamp("1995-01-03") and close[0] == 2.0
            os.remove(os.path.join(folder, data.INDEX_FILE))
            try:
                data.load_index()
                assert False, "a missing index must stop"
            except RuntimeError as error:
                assert data.INDEX_FILE in str(error) and "--download" in str(error)
        finally:
            data.RAW_DIR = original


# ---------------------------------------------------------------- pipeline guards


def test_compute_refuses_unstamped_caches():
    from stages import compute

    original = compute.processed_dir
    with tempfile.TemporaryDirectory() as folder:
        compute.processed_dir = lambda market, scale: folder
        try:
            open(os.path.join(folder, "eigen.csv"), "w").close()
            compute.run("SP500", "1M")
        except RuntimeError as error:
            assert "without params.json" in str(error)
            return
        finally:
            compute.processed_dir = original
    raise AssertionError("compute must stop on caches without params.json")


def test_check_cache_params():
    import json

    stored = {"M": 22, "shift": 5, "source sha256": {"src/data.py": "a", "src/eigen.py": "b", "src/features.py": "c"}}
    original = data.processed_dir, data.cache_params
    with tempfile.TemporaryDirectory() as folder:
        with open(os.path.join(folder, "params.json"), "w") as f:
            json.dump(stored, f)
        data.processed_dir = lambda market, scale: folder
        try:
            data.cache_params = lambda market, scale: stored
            data.check_cache_params("SP500", "1M")
            other_code = {"source sha256": {**stored["source sha256"], "src/eigen.py": "x"}}
            for changed, named in [({"M": 66}, "M"), (other_code, "the code of src/eigen.py")]:
                data.cache_params = lambda market, scale: {**stored, **changed}
                try:
                    data.check_cache_params("SP500", "1M")
                except RuntimeError as error:
                    assert named in str(error)
                    continue
                raise AssertionError(f"a change of {named} must stop the stage")
        finally:
            data.processed_dir, data.cache_params = original


def test_git_outside_a_checkout():
    import run

    original = run.ROOT
    with tempfile.TemporaryDirectory() as folder:
        run.ROOT = folder
        try:
            assert run.git("rev-parse", "HEAD") is None
        finally:
            run.ROOT = original


def test_manifest_status():
    from argparse import Namespace

    import run

    original = run.RESULTS_DIR
    args = Namespace(market=None, scale=None, stage=None, download=False, full=True, fresh=True)
    with tempfile.TemporaryDirectory() as folder:
        run.RESULTS_DIR = folder
        try:
            assert run.last_complete_run() is None
            run.write_manifest(args, {"commit": "abc", "clean": True, "time": "t0"}, [], "complete")
            run.write_manifest(args, {"commit": "def", "clean": False, "time": "t1"}, [], "running")
            run.write_manifest(args, {"commit": "ghi", "clean": False, "time": "t2"}, [], "partial: states")
            with open(os.path.join(folder, "run_manifest.json")) as f:
                manifest = json.load(f)
            assert manifest["status"] == "partial: states" and manifest["git commit"] == "ghi"
            last = manifest["last complete run"]
            assert last["git commit"] == "abc" and last["start"] == "t0"
            run.save_times([{"stage": "states", "market": "SP500", "scale": "1M", "seconds": 1.0}], "t2")
            assert pd.read_csv(os.path.join(folder, "run_times.csv"))["run start"].tolist() == ["t2"]
        finally:
            run.RESULTS_DIR = original


def test_report_run_times():
    from argparse import Namespace

    import report
    import run

    args = Namespace(market=None, scale=None, stage=None, download=False, full=True, fresh=False)
    saved = (run.RESULTS_DIR, run.RAW_DIR, run.ROOT, run.run_step, report.RESULTS_DIR, report.REPORTS_DIR)
    names = [
        "compute",
        "states",
        "trajectories",
        "risk_score",
        "out_of_sample",
        "bubbles",
        "subsystem",
        "report",
        "figures",
        "regression",
    ]

    def fake_step(fail_at):
        # each step takes 10 s more than the last; the report step writes story.md as report.py would mid-run
        def step(name, command, cwd, log, run_start):
            if name == "report":
                with open(os.path.join(report.REPORTS_DIR, "story.md"), "w", encoding="utf-8") as f:
                    f.write("\n".join(["# Story", "", "body | kept", ""] + report.run_times()))
            return (1 if name == fail_at else 0), 10.0 * (names.index(name) + 1) + 0.5

        return step

    with tempfile.TemporaryDirectory() as folder:
        for sub in ["results", "raw", "reports"]:
            os.makedirs(os.path.join(folder, sub))
        # rows of an older run that the report must not show
        pd.DataFrame(
            {"stage": ["regression"], "market": ["all"], "scale": ["all"], "seconds": [332.0], "run start": ["old"]}
        ).to_csv(os.path.join(folder, "results", "run_times.csv"), index=False)
        run.RESULTS_DIR = report.RESULTS_DIR = os.path.join(folder, "results")
        run.RAW_DIR, run.ROOT, report.REPORTS_DIR = os.path.join(folder, "raw"), folder, os.path.join(folder, "reports")
        try:
            run.run_step = fake_step(None)
            assert run.run_full(args, {"commit": "abcdef123", "clean": True, "time": "t0"}) == 0
            with open(os.path.join(folder, "reports", "story.md"), encoding="utf-8") as f:
                text = f.read()
            assert text.startswith("# Story\n\nbody | kept\n\n## Run times (s)\n\n") and "No times" not in text
            rows = [line for line in text.splitlines() if line.startswith("| ") and "kept" not in line][1:]
            assert [row.split(" | ")[0][2:] for row in rows] == names
            assert [float(row.split(" | ")[1].rstrip(" |")) for row in rows] == [10.0 * i + 0.5 for i in range(1, 11)]
            assert "332" not in text and "commit abcdef1" in text and "total 555.0 s" in text
            report.update_run_times()
            with open(os.path.join(folder, "reports", "story.md"), encoding="utf-8") as f:
                assert f.read() == text
            run.run_step = fake_step("regression")
            assert run.run_full(args, {"commit": "abcdef123", "clean": True, "time": "t1"}) == 1
            with open(os.path.join(folder, "reports", "story.md"), encoding="utf-8") as f:
                text = f.read()
            assert "No times" in text and "failed at step regression" in text and "| compute |" not in text
            manifest_path = os.path.join(folder, "results", "run_manifest.json")
            story = os.path.join(folder, "reports", "story.md")
            manifest = {
                "status": "complete",
                "git commit": None,
                "start": "t2",
                "end": "t3",
                "steps": [{"step": "compute", "seconds": 1.5}],
            }
            for newline in [b"\n", b"\r\n"]:
                with open(manifest_path, "w") as f:
                    json.dump(manifest, f)
                prefix = newline.join([b"# Story", b"", b"caf\xc3\xa9 | kept", b""])
                with open(story, "wb") as f:
                    f.write(prefix + newline + newline.join([b"## Run times (s)", b"", b"old", b""]))
                report.update_run_times()
                with open(story, "rb") as f:
                    data = f.read()
                assert data.startswith(prefix + newline + b"## Run times (s)") and b"no git commit recorded" in data
                assert b"| compute | 1.5 |" in data and b"old" not in data
                assert (b"\r\n" in data) == (newline == b"\r\n") and data.count(b"\n") == data.count(newline)
            manifest["steps"] = [{"seconds": 1.0}]
            with open(manifest_path, "w") as f:
                json.dump(manifest, f)
            try:
                report.update_run_times()
                raise AssertionError("a broken manifest was rendered")
            except KeyError:
                pass
            with open(story, "rb") as f:
                assert f.read() == data
        finally:
            (run.RESULTS_DIR, run.RAW_DIR, run.ROOT, run.run_step, report.RESULTS_DIR, report.REPORTS_DIR) = saved


def test_panel_from_universe():
    from src import download

    days = pd.DatetimeIndex(pd.bdate_range("2021-01-04", "2021-03-31"))
    fake = pd.DataFrame(
        {"B": np.linspace(10, 20, len(days)), "A": np.linspace(5, 6, len(days)), "C": np.linspace(1, 2, len(days))},
        index=days,
    )
    universe = pd.DataFrame(
        {"ticker": ["A", "B", "C"], "tier": ["GROWTH", "CORE", ""], "included": [True, True, False]}
    )
    original = (download.RAW_DIR, download.download)
    with tempfile.TemporaryDirectory() as folder:
        universe.to_csv(os.path.join(folder, "AI_universe.csv"), index=False)
        download.RAW_DIR = folder
        download.download = lambda tickers, *period: (fake[tickers], {})
        try:
            name = download.from_universe("AI", "2021-01-04", "2021-03-31")
            panel = pd.read_csv(os.path.join(folder, name))
        finally:
            download.RAW_DIR, download.download = original
    assert name == "AI_ClosingPrice_2.csv"
    assert list(panel.columns) == ["Date", "CORE_B", "GROWTH_A"]
    # NYSE sessions only: 2021-01-18 (Martin Luther King Jr. Day) is not a session
    assert "18-01-2021" not in set(panel["Date"]) and panel["Date"].iloc[0] == "04-01-2021"
    broken = fake.copy()
    broken.loc[days[11], "A"] = np.nan
    for case, response in [
        ("lost ticker", lambda tickers, *period: (fake[["B"]], {"A": "no_close_prices_returned"})),
        ("incomplete ticker", lambda tickers, *period: (broken[tickers], {})),
        ("missing session", lambda tickers, *period: (fake[tickers].drop(days[5]), {})),
    ]:
        with tempfile.TemporaryDirectory() as folder:
            universe.to_csv(os.path.join(folder, "AI_universe.csv"), index=False)
            download.RAW_DIR = folder
            download.download = response
            try:
                download.from_universe("AI", "2021-01-04", "2021-03-31")
                raise AssertionError(f"accepted: {case}")
            except SystemExit as stop:
                assert ("missing" in str(stop) and "nothing was written" in str(stop)) or "sessions" in str(stop)
            finally:
                download.RAW_DIR, download.download = original
            assert os.listdir(folder) == ["AI_universe.csv"], f"{case}: a panel was written"


def test_preflight_inputs():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checks"))
    import preflight

    days = pd.bdate_range("2021-01-04", periods=40)
    prices = pd.DataFrame(
        {"Date": days.strftime("%d-%m-%Y"), "X_A": np.linspace(1, 2, 40), "X_B": np.linspace(3, 4, 40)}
    )
    original = (preflight.RAW_DIR, preflight.CHUNK_ROWS, preflight.price_dates)
    with tempfile.TemporaryDirectory() as folder:
        preflight.RAW_DIR = folder
        preflight.CHUNK_ROWS = 7
        try:
            prices.to_csv(os.path.join(folder, "P.csv"), index=False)
            assert preflight.bad_prices("P.csv") == 0
            broken = prices.copy()
            broken.loc[3, "X_A"] = 0.0
            broken.loc[30, "X_B"] = np.nan
            broken.to_csv(os.path.join(folder, "P.csv"), index=False)
            assert preflight.bad_prices("P.csv") == 2
            pd.DataFrame(
                {"ticker": ["A", "B", "C"], "column": ["X_A", "X_B", "X_C"], "included": [True, True, False]}
            ).to_csv(os.path.join(folder, "M_universe.csv"), index=False)
            assert preflight.universe_columns("M") == ["X_A", "X_B"] and preflight.universe_columns("N") is None
            preflight.price_dates = lambda market: pd.Series(days)
            table = prices.copy()
            table["Date"] = days
            expected = eigen.eigen_entropy_epochs(data.log_returns(table), 22, 5)["End_Date"]
            assert (preflight.epoch_end_dates("SP500", "1M") == pd.DatetimeIndex(expected)).all()
        finally:
            preflight.RAW_DIR, preflight.CHUNK_ROWS, preflight.price_dates = original


def test_out_of_sample_scheme():
    from stages import out_of_sample

    days = pd.bdate_range("2015-01-01", "2019-12-31")
    starts = pd.Series(days[0 : len(days) - 22 : 5])
    ends = pd.Series(days[21 : len(days) - 1 : 5][: len(starts)])
    features = pd.DataFrame({"Date": starts, "End_Date": ends})
    rng = np.random.default_rng(3)
    mu = np.concatenate([rng.normal(0.2, 0.02, 100), rng.normal(0.4, 0.02, 100), rng.normal(0.6, 0.02, 100)])
    mu = mu[: len(features)] if len(mu) >= len(features) else np.resize(mu, len(features))
    features["mu"] = mu
    blocks = stats.walk_forward_blocks(starts, ends, 2018)
    result = out_of_sample._scheme(features, "walk-forward", blocks, ["mu"], mu)
    tested = np.concatenate([test for _, test in blocks])
    assert set(result["status"][tested]) <= {"fitted", "skipped"} and (result["status"][: tested[0]] == "").all()
    fitted = result["status"] == "fitted"
    assert (result["codes"][fitted] >= 0).all() and (result["codes"][~fitted] == -1).all()
    assert (result["block"][tested] != "").all() and (result["garch converged"] == "").all()
    train, test = blocks[0]
    try:
        out_of_sample._scheme(features, "split", [(np.append(train, test[0]), test)], ["mu"], mu)
        raise AssertionError("an overlapping training window was accepted")
    except AssertionError as error:
        assert "accepted" not in str(error)


def test_md_table_pipes():
    import re

    from report import md_table

    table = md_table(pd.DataFrame({"P(S3 | crisis)": ["a | b", 0.25], "link": ["![t](x.png)", 3]}))
    counts = [len(re.findall(r"(?<!\\)\|", line)) for line in table.split("\n")]
    assert counts == [3, 3, 3, 3] and "P(S3 \\| crisis)" in table and "![t](x.png)" in table and "0.25" in table


def test_ai_rule():
    from src import download

    assert download.ai_tier("MSFT", "Software - Infrastructure") == "CORE"
    assert download.ai_tier("X", "Semiconductors") == "CORE"
    assert download.ai_tier("X", "Computer Hardware") == "GROWTH"
    assert download.ai_tier("X", "Software - Infrastructure") == "SOFTWARE"
    assert download.ai_tier("X", "Software - Application") == ""
    kept, below = download.top_n(["A", "B", "C", "D"], {"A": 1.0, "B": 3.0, "C": 3.0, "D": 2.0}, 2)
    assert kept == ["B", "C"] and below == ["D", "A"]
    try:
        download.top_n(["A"], {"A": 1.0}, 2)
        assert False, "a pool smaller than n must stop"
    except ValueError as error:
        assert "only 1" in str(error)


def test_recorded_profiles():
    from src import download

    record = pd.DataFrame(
        {
            "ticker": ["MSFT", "NVDA", "BANK", "BOND", "ETF"],
            "name": ["Microsoft", "NVIDIA", "Bank Corp", "Notes due 2030", "Fund"],
            "industry": ["Software - Infrastructure", "Semiconductors", "Banks - Regional", np.nan, ""],
            "reason": [np.nan, np.nan, "industry_not_in_rule", "no_industry", "not_equity"],
        }
    )
    asked = []

    def fetch(ticker):
        asked.append(ticker)
        return {"industry": "changed", "long_name": f"{ticker} Inc", "quote_type": "EQUITY"}

    profiles = download.recorded_profiles(record, fetch)
    assert asked == ["MSFT", "NVDA"]
    assert profiles["NVDA"] == {"industry": "Semiconductors", "long_name": "NVDA Inc", "quote_type": "EQUITY"}
    assert profiles["BANK"]["industry"] == "Banks - Regional" and profiles["BOND"]["industry"] == ""
    assert profiles["ETF"]["quote_type"] not in ("EQUITY", "")


def test_tech_choose():
    from src import download

    table = pd.DataFrame()
    table["ticker"] = ["A", "B", "BB", "C", "D", "E", "F"]
    table["industry"] = [
        "Semiconductors",
        "Software - Application",
        "Software - Application",
        "Banks - Regional",
        "Solar",
        "Telecom Services",
        "Semiconductors",
    ]
    table["long_name"] = ["A Inc", "B Inc", "B Inc", "C Inc", "D Inc", "E Inc", "F Inc"]
    table["quote_type"] = ["EQUITY"] * 7
    table["dollar_volume"] = [5.0, 3.0, 4.0, 9.0, 2.0, 2.0, np.nan]
    table["reason"] = [""] * 7
    reasons = download.tech_choose(table, 3)
    assert reasons == {
        "B": "duplicate_share_class",
        "C": "industry_not_in_rule",
        "E": "below_top_n",
        "F": "no_dollar_volume",
    }
    try:
        download.tech_choose(table, 5)
        assert False, "a pool smaller than n must stop"
    except ValueError as error:
        assert "only 4" in str(error)


def test_supplementary_captions():
    import re

    import figures

    for name, caption in figures.SUPPLEMENTARY.items():
        text = caption.format(name="NAME", join=",", vix="VIX", measures="MEASURES", main_text="")
        assert not re.search(r"\{\{|\}\}|\{(name|join|vix|measures|main_text)\}", text), name


def main():
    failures = []
    tests = [(name, value) for name, value in globals().items() if name.startswith("test_") and callable(value)]
    for name, test in tests:
        try:
            test()
            print(f"  [ok] {name}", flush=True)
        except Exception as error:
            failures.append(name)
            print(f"  [FAIL] {name}: {type(error).__name__}: {error}", flush=True)
    if failures:
        print(f"FAILED: {len(failures)} of {len(tests)} tests: {failures}", flush=True)
        sys.exit(1)
    print(f"all {len(tests)} tests passed", flush=True)


if __name__ == "__main__":
    main()
