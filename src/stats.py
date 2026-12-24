"""Bootstrap, scaling fit, clusterings, out-of-sample refits, market conditions and the risk score."""

import numpy as np
import pandas as pd
from arch import arch_model
from hmmlearn.hmm import GaussianHMM
from scipy.ndimage import maximum_filter
from scipy.special import logsumexp
from scipy.stats import f as f_distribution
from scipy.stats import gaussian_kde, multivariate_normal
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.mixture import GaussianMixture

from config import (
    BUBBLE_MONTHS,
    BUBBLE_RISE,
    CONDITIONS,
    CRISIS_DRAWDOWN,
    EIGEN_FEATURES,
    FEATURES,
    GMM_N_INIT,
    HMM_N_ITER,
    HMM_N_SEEDS,
    K_RULE_BIC,
    KMEANS_N_INIT,
    PATH_STEP,
    PCA_VARIANCE,
    RANDOM_STATE,
)
from src.data import EVENTS, load_index


def circular_block_indices(n, block_length, rng):
    # Politis and Romano (1992): blocks wrap from the last epoch to the first
    starts = rng.integers(0, n, size=int(np.ceil(n / block_length)))
    indices = []
    for start in starts:
        for j in range(block_length):
            indices.append((start + j) % n)
    return np.array(indices[:n])


def gmm_bic(U, k_max):
    bic = []
    for k in range(1, k_max + 1):
        gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=GMM_N_INIT, random_state=RANDOM_STATE)
        gmm.fit(U)
        bic.append(gmm.bic(U))
    return np.array(bic)


def choose_k(bic):
    return int(np.where(bic <= bic.min() + K_RULE_BIC)[0][0]) + 1


def scaling_curve(mu, alpha, beta):
    return alpha * np.exp(-beta * mu)


def adjusted_r2(y, y_hat):
    n = len(y)
    r2 = 1 - np.sum((y - y_hat) ** 2) / np.sum((y - np.mean(y)) ** 2)
    return 1 - (1 - r2) * (n - 1) / (n - 2)


def fit_scaling(mu, d):
    keep = d > 0
    slope, intercept = np.polyfit(mu[keep], np.log(d[keep]), 1)
    return np.exp(intercept), -slope, adjusted_r2(np.log(d[keep]), intercept + slope * mu[keep])


def phase_density(U, limits, points=200):
    low, high = limits
    uu, vv = np.meshgrid(np.linspace(low[0], high[0], points), np.linspace(low[1], high[1], points))
    density = gaussian_kde(U.T)(np.vstack([uu.ravel(), vv.ravel()])).reshape(uu.shape)
    return uu, vv, density


def density_maxima(uu, vv, density):
    peaks = (density == maximum_filter(density, size=15)) & (density > 0.1 * density.max())
    maxima = []
    for r, c in zip(*np.where(peaks)):
        maxima.append((uu[r, c], vv[r, c], density[r, c] / density.max()))
    return maxima


def order_labels(labels, values):
    states = np.unique(labels)
    means = []
    for s in states:
        means.append(values[labels == s].mean())
    new_labels = np.zeros(len(labels), dtype=int)
    for new, old in enumerate(states[np.argsort(means)]):
        new_labels[labels == old] = new
    return new_labels


def transition_matrix(labels, k, step):
    counts = np.zeros((k, k), dtype=int)
    for i in range(len(labels) - step):
        counts[labels[i], labels[i + step]] += 1
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, totals, out=np.full((k, k), np.nan), where=totals > 0)
    assert np.allclose(shares[totals[:, 0] > 0].sum(axis=1), 1)
    return counts, shares


def run_lengths(labels, k, step):
    # in epochs of the unthinned sequence
    thinned = labels[::step]
    runs = [[] for _ in range(k)]
    start = 0
    for i in range(1, len(thinned) + 1):
        if i == len(thinned) or thinned[i] != thinned[start]:
            runs[thinned[start]].append((i - start) * step)
            start = i
    return runs


def zscore(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)


def feature_space(metrics, eigen):
    same = len(metrics) == len(eigen) and (metrics["Date"].values == eigen["Date"].values).all()
    assert same, "feature tables differ in dates"
    table = pd.DataFrame()
    table["Date"] = metrics["Date"]
    for name in FEATURES + EIGEN_FEATURES:
        table[name] = (eigen if name in eigen.columns else metrics)[name].values
    return table


def same_epochs(table, eigen, name):
    columns = [column for column in ["Date", "End_Date"] if column in table.columns]
    if len(table) != len(eigen) or not columns:
        raise ValueError(f"{name}: {len(table)} rows and columns {columns}, against {len(eigen)} epochs")
    for column in columns:
        ours = pd.DatetimeIndex(pd.to_datetime(table[column]))
        theirs = pd.DatetimeIndex(pd.to_datetime(eigen[column]))
        if not ours.equals(theirs):
            raise ValueError(f"{name}: its {column} differs from the epochs of eigen.csv (an older file?)")
        if not (ours.is_unique and ours.is_monotonic_increasing):
            raise ValueError(f"{name}: its {column} is not unique and in time order")


def principal_components(features):
    # the components are not whitened
    return PCA(n_components=PCA_VARIANCE, svd_solver="full").fit_transform(zscore(features))


def pca_table(features, names, mu):
    # the sign of a component is arbitrary
    Z = zscore(features)
    pca = PCA(n_components=PCA_VARIANCE, svd_solver="full").fit(Z)
    scores = pca.transform(Z)
    table = pd.DataFrame()
    table["component"] = [f"PC{c + 1}" for c in range(pca.n_components_)]
    table["variance share"] = pca.explained_variance_ratio_
    table["r with mu"] = [np.corrcoef(scores[:, c], mu)[0, 1] for c in range(pca.n_components_)]
    for j, name in enumerate(names):
        table[name] = pca.components_[:, j]
    return table


def paired_ratio_bootstrap(numerators, denominators, block_length, B):
    # rows are contributions already formed (an epoch or a pair), so a block join forms no new pair
    numerators = np.asarray(numerators, dtype=float)
    denominators = np.asarray(denominators, dtype=float)
    assert numerators.shape == denominators.shape and numerators.ndim == 2
    out = np.full((B, numerators.shape[1]), np.nan)
    for seed in range(B):
        idx = circular_block_indices(len(numerators), block_length, np.random.default_rng(seed))
        top = numerators[idx].sum(axis=0)
        bottom = denominators[idx].sum(axis=0)
        out[seed] = np.divide(top, bottom, out=np.full(len(top), np.nan), where=bottom > 0)
    return out


def hmm_warned(history):
    # hmmlearn's rule for "Model is not converging"
    assert history.maxlen is None, "the convergence history must keep every iteration"
    return bool(np.any(np.diff(np.array(history)) < -(np.finfo(float).eps ** 0.5)))


def fit_model(X, algorithm, k, repeat=None):
    # repeat r takes HMM seeds from (r + 1) x HMM_N_SEEDS, so no repeat reuses the default's 0 ... HMM_N_SEEDS - 1
    state = RANDOM_STATE if repeat is None else repeat
    first_seed = 0 if repeat is None else (repeat + 1) * HMM_N_SEEDS
    if algorithm == "kmeans":
        model = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=state).fit(X)
        return model, {"inertia": model.inertia_, "iterations": model.n_iter_}
    if algorithm == "gmm":
        model = GaussianMixture(n_components=k, covariance_type="full", n_init=GMM_N_INIT, random_state=state).fit(X)
        return model, {
            "log-likelihood": model.score(X) * len(X),
            "converged": model.converged_,
            "iterations": model.n_iter_,
        }
    if algorithm == "hmm":
        best = None
        best_ll = -np.inf
        best_seed = None
        for seed in range(first_seed, first_seed + HMM_N_SEEDS):
            model = GaussianHMM(n_components=k, covariance_type="full", n_iter=HMM_N_ITER, random_state=seed).fit(X)
            ll = model.score(X)
            if ll > best_ll:
                best = model
                best_ll = ll
                best_seed = seed
        # hmmlearn also flags reaching n_iter or a falling log-likelihood as converged, so the iterations are kept
        diagnostics = {
            "log-likelihood": best_ll,
            "converged": best.monitor_.converged,
            "iterations": best.monitor_.iter,
            "hmm seed kept": best_seed,
            "hmm seed warned": hmm_warned(best.monitor_.history),
        }
        return best, diagnostics
    raise ValueError(f"unknown algorithm {algorithm}")


def fit_labels(X, algorithm, k, repeat=None):
    model, diagnostics = fit_model(X, algorithm, k, repeat)
    return model.predict(X), diagnostics


def crisis_scores(flags, actual):
    return (
        precision_score(actual, flags, zero_division=0),
        recall_score(actual, flags, zero_division=0),
        f1_score(actual, flags, zero_division=0),
    )


def f1_bootstrap(flags, actual, block_length, B):
    f1 = np.zeros((B, flags.shape[1]))
    for seed in range(B):
        idx = circular_block_indices(len(actual), block_length, np.random.default_rng(seed))
        for c in range(flags.shape[1]):
            f1[seed, c] = f1_score(actual[idx], flags[idx, c], zero_division=0)
    return f1


def walk_forward_blocks(starts, ends, first_year):
    # training epochs end before the first test epoch starts, so no window shares a day
    starts = pd.DatetimeIndex(starts)
    ends = pd.DatetimeIndex(ends)
    blocks = []
    for year in range(first_year, ends[-1].year + 1):
        test = np.flatnonzero(ends.year == year)
        if len(test) > 0:
            blocks.append((np.flatnonzero(ends < starts[test[0]]), test))
    return blocks


def split_block(starts, ends, split_date):
    starts = pd.DatetimeIndex(starts)
    ends = pd.DatetimeIndex(ends)
    test = np.flatnonzero(ends >= pd.Timestamp(split_date))
    return np.flatnonzero(ends < starts[test[0]]), test


def garch_volatility(returns, n_train):
    # the recursion is written out because arch's fix() starts it from the mean of the whole series
    returns = np.asarray(returns, dtype=float)
    model = arch_model(returns[:n_train], vol="GARCH", p=1, q=1, rescale=False)
    fit = model.fit(disp="off")
    mean, omega, alpha, beta = fit.params[["mu", "omega", "alpha[1]", "beta[1]"]]
    # arch's start: the backcast of the training residuals around their own mean
    backcast = model.volatility.backcast(returns[:n_train] - returns[:n_train].mean())
    errors = returns - mean
    sigma2 = np.zeros(len(returns))
    sigma2[0] = omega + (alpha + beta) * backcast
    for t in range(1, len(returns)):
        sigma2[t] = omega + alpha * errors[t - 1] ** 2 + beta * sigma2[t - 1]
    return np.sqrt(sigma2), bool(fit.convergence_flag == 0)


def fit_out_of_sample(train, test, mu_train, k):
    train = np.asarray(train, dtype=float)
    test = np.asarray(test, dtype=float)
    mean = train.mean(axis=0)
    sd = train.std(axis=0)
    pca = PCA(n_components=PCA_VARIANCE, svd_solver="full").fit((train - mean) / sd)
    model, _ = fit_model(pca.transform((train - mean) / sd), "gmm", k)
    labels = model.predict(pca.transform((train - mean) / sd))
    if len(np.unique(labels)) < k:
        return None
    rank = np.argsort(np.argsort([mu_train[labels == s].mean() for s in range(k)]))
    return rank[labels], rank[model.predict(pca.transform((test - mean) / sd))]


def condition_groups(table):
    # a recovery broken by a nested crisis is several runs
    groups = [("all", [table])]
    runs = (table["episode"] != table["episode"].shift()).cumsum()
    for condition in CONDITIONS:
        inside = table["condition"] == condition
        groups.append((condition, [run for _, run in table[inside].groupby(runs[inside], sort=False)]))
    return groups


def condition_row(runs, mu_column, state_column, names):
    k = len(names)
    epochs = sum(len(run) for run in runs)
    row = {"epochs": epochs, "mean mu": np.mean([m for run in runs for m in run[mu_column]]) if epochs else np.nan}
    counts = np.zeros((k, k))
    codes = []
    for run in runs:
        run_codes = np.array([names.index(state) for state in run[state_column]])
        codes += list(run_codes)
        if len(run_codes) > PATH_STEP:
            counts += transition_matrix(run_codes, k, PATH_STEP)[0]
    codes = np.array(codes)
    for s, state in enumerate(names):
        row[f"share {state}"] = float(np.mean(codes == s)) if len(codes) else np.nan
    totals = counts.sum(axis=1)
    for s in range(k):
        for t in range(k):
            row[f"{names[s]} -> {names[t]}"] = counts[s, t] / totals[s] if totals[s] > 0 else np.nan
    return row


def drawdown_spells(close, lo, hi):
    spells = []
    peak = lo
    for t in range(lo + 1, hi + 1):
        if t == hi or close[t] >= close[peak]:
            if t - peak > 1:
                spells.append((peak, peak + int(np.argmin(close[peak:t])), t))
            if t < hi:
                peak = t
    return spells


def dated_crises(close, lo, hi, parent, crises):
    for p, trough, end in drawdown_spells(close, lo, hi):
        if 1 - close[trough] / close[p] >= CRISIS_DRAWDOWN:
            crises.append((p, trough, end, parent))
            dated_crises(close, trough, end, len(crises) - 1, crises)
    return crises


def market_conditions(dates, close):
    # crisis wins an overlap, then recovery, then bubble
    dates = pd.DatetimeIndex(dates)
    close = np.asarray(close, dtype=float)
    n = len(close)
    crises = dated_crises(close, 0, n, None, [])

    condition = np.full(n, "normal", dtype=object)
    tag = np.full(n, None, dtype=object)
    rows = []
    tags = []
    for p, trough, end, parent in crises:
        inside = [
            name for name, kind, day in EVENTS if kind == "crisis" and dates[p] <= pd.Timestamp(day) <= dates[trough]
        ]
        tags.append(", ".join(inside) if inside else str(dates[p].year))
    for (p, trough, end, parent), name in zip(crises, tags):
        first = dates.searchsorted(dates[p] - pd.DateOffset(months=BUBBLE_MONTHS))
        # a nested crisis has no bubble: its run-up is the recovery it sits in
        rise = close[p] / close[first] - 1 if dates[0] <= dates[p] - pd.DateOffset(months=BUBBLE_MONTHS) else np.nan
        bubble = parent is None and rise >= BUBBLE_RISE
        if bubble:
            condition[first:p] = "bubble"
            tag[first:p] = name
        rows.append(
            {
                "crisis": name,
                "inside": "" if parent is None else tags[parent],
                "peak": dates[p],
                "trough": dates[trough],
                "regained": dates[end] if end < n else pd.NaT,
                "drawdown": 1 - close[trough] / close[p],
                "bubble start": dates[first] if bubble else pd.NaT,
                "rise into the peak": rise,
            }
        )
    # a nested recovery comes after the one it sits in, so its days take its own tag
    for (p, trough, end, parent), name in zip(crises, tags):
        condition[trough + 1 : end] = "recovery"
        tag[trough + 1 : end] = name
    for (p, trough, end, parent), name in zip(crises, tags):
        condition[p : trough + 1] = "crisis"
        tag[p : trough + 1] = name
    return condition, tag, pd.DataFrame(rows)


def epoch_conditions(start_dates, end_dates):
    dates, close = load_index()
    condition, tag, _ = market_conditions(dates, close)
    first = pd.DatetimeIndex(dates).get_indexer(pd.DatetimeIndex(start_dates))
    last = pd.DatetimeIndex(dates).get_indexer(pd.DatetimeIndex(end_dates))
    assert (first >= 0).all() and (last >= 0).all(), "an epoch starts or ends on a day missing from the index file"
    conditions = []
    episodes = []
    for a, b in zip(first, last):
        days = condition[a : b + 1]
        values, counts = np.unique(days.astype(str), return_counts=True)
        if (days == "crisis").any():
            chosen = "crisis"
        elif counts.max() > len(days) / 2:
            chosen = values[int(np.argmax(counts))]
        else:
            chosen = "unclassified"
        # a window can touch two episodes of one condition
        tags = pd.Series(tag[a : b + 1][days == chosen]).dropna()
        conditions.append(chosen)
        episodes.append(None if tags.empty else f"{chosen} {tags.value_counts().index[0]}")
    table = pd.DataFrame(index=end_dates.index)
    table["condition"] = conditions
    table["episode"] = episodes
    runs = (table["condition"] != table["condition"].shift()).cumsum()
    for _, run in table.groupby(runs):
        if run["episode"].isna().all():
            years = end_dates[run.index]
            table.loc[run.index, "episode"] = f"{run['condition'].iloc[0]} {years.iloc[0].year}-{years.iloc[-1].year}"
    assert table["episode"].notna().all()
    return table


def state_bootstrap(codes, starts, ends, state, block_length, B):
    out = np.full((B, 2), np.nan)
    for seed in range(B):
        rng = np.random.default_rng(seed)
        idx = circular_block_indices(len(codes), block_length, rng)
        out[seed, 0] = np.mean(codes[idx] == state)
        if len(starts) == 0:
            continue
        idx = circular_block_indices(len(starts), block_length, rng)
        leaving = starts[idx] == state
        if leaving.any():
            out[seed, 1] = np.mean(ends[idx][leaving] == state)
    return out


def state_gaussians(U, codes, k):
    means = np.zeros((k, 2))
    covs = np.zeros((k, 2, 2))
    shares = np.zeros(k)
    for s in range(k):
        inside = codes == s
        assert inside.sum() >= 3, f"state S{s + 1} has {int(inside.sum())} epochs; a Gaussian needs at least 3"
        means[s] = U[inside].mean(axis=0)
        covs[s] = np.cov(U[inside], rowvar=False)
        shares[s] = inside.mean()
    return means, covs, shares


def phase_score(points, means, covs, shares):
    k = len(shares)
    log_p = np.zeros((len(points), k))
    for s in range(k):
        log_p[:, s] = np.log(shares[s]) + multivariate_normal.logpdf(points, means[s], covs[s])
    P = np.exp(log_p - logsumexp(log_p, axis=1, keepdims=True))
    return P, P @ np.linspace(0, 1, k)


def score_field(U, means, covs, shares, points=200):
    pad = 0.05 * (U.max(axis=0) - U.min(axis=0))
    grid_u, grid_v = np.meshgrid(
        np.linspace(U[:, 0].min() - pad[0], U[:, 0].max() + pad[0], points),
        np.linspace(U[:, 1].min() - pad[1], U[:, 1].max() + pad[1], points),
    )
    field = phase_score(np.column_stack([grid_u.ravel(), grid_v.ravel()]), means, covs, shares)[1].reshape(grid_u.shape)
    return grid_u, grid_v, field


def granger_test(cause, effect, lag):
    cause = np.asarray(cause, dtype=float)
    effect = np.asarray(effect, dtype=float)
    n = len(effect) - lag
    y = effect[lag:]
    restricted = np.column_stack([np.ones(n)] + [effect[lag - j : len(effect) - j] for j in range(1, lag + 1)])
    full = np.column_stack([restricted] + [cause[lag - j : len(cause) - j] for j in range(1, lag + 1)])
    rss = []
    for X in [restricted, full]:
        rss.append(np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2))
    df_resid = n - 2 * lag - 1
    F = (rss[0] - rss[1]) / lag / (rss[1] / df_resid)
    return F, f_distribution.sf(F, lag, df_resid), n
