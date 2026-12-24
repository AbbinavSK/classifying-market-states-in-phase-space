"""The risk, network and topological features of metrics.csv (Samal et al. 2021, Kulkarni et al. 2024)."""

import warnings

import cvxpy as cvx
import networkx as nx
import numpy as np
import pandas as pd
from arch import arch_model
from ripser import ripser
from scipy.sparse.csgraph import csgraph_from_dense, minimum_spanning_tree, shortest_path

from src.data import epoch_starts, log_returns

EPS = 1e-12  # weights, bars and lengths at or below this count as zero


def mst_threshold_graph(C, D, stock_names, corr_threshold):
    n = C.shape[0]
    mst = minimum_spanning_tree(D).tocoo()
    G = nx.Graph()
    G.add_nodes_from(stock_names)
    for u, v, w in zip(mst.row, mst.col, mst.data):
        G.add_edge(stock_names[u], stock_names[v], weight=float(w))
    for i in range(n):
        for j in range(i + 1, n):
            if C[i, j] >= corr_threshold:
                G.add_edge(stock_names[i], stock_names[j], weight=float(D[i, j]))
    return G


def markowitz_risk(epoch):
    Sigma = np.cov(epoch.iloc[:, 1:].to_numpy(dtype=float), rowvar=False)
    w = cvx.Variable(Sigma.shape[0])
    problem = cvx.Problem(cvx.Minimize(cvx.quad_form(w, Sigma)), [w >= 0, cvx.sum(w) == 1])
    problem.solve(solver="SCS", verbose=False)
    if w.value is None or problem.status not in ["optimal", "optimal_inaccurate"]:
        raise RuntimeError(f"Markowitz: SCS returned status {problem.status}")
    if problem.status == "optimal_inaccurate":
        warnings.warn("Markowitz: SCS returned status optimal_inaccurate", RuntimeWarning)
    weights = np.asarray(w.value).reshape(-1)
    return np.sqrt(max(float(weights.T @ Sigma @ weights), 0.0))


def network_entropy(G):
    # entropy of the remaining-degree distribution q(k - 1) = k P(k) / <k>
    degrees = [d for _, d in G.degree()]
    P = {}
    for d in degrees:
        P[d] = P.get(d, 0) + 1
    for k in P:
        P[k] /= len(degrees)
    mean_k = sum(k * p for k, p in P.items())
    q = {}
    for k, p in P.items():
        if k > 0:
            q[k - 1] = q.get(k - 1, 0) + k * p / mean_k
    return -sum(p * np.log(p) for p in q.values() if p > 0)


def edge_weights(G):
    # inf marks a missing edge, so an edge of weight 0 stays an edge
    return nx.to_numpy_array(G, weight="weight", nonedge=np.inf)


def communication_efficiency(G):
    S = shortest_path(csgraph_from_dense(edge_weights(G), null_value=np.inf), directed=False)
    N = len(S)
    lengths = S[~np.eye(N, dtype=bool)]
    lengths = lengths[np.isfinite(lengths) & (lengths != 0)]
    return float(np.sum(1 / lengths) / (N * (N - 1)))


def forman_ricci(G):
    # unit node weights: w_e F(e) = 2 - sum of sqrt(w_e / w) over the other edges at u and v
    # = 4 - sqrt(w_e) (S_u + S_v), with S_a the sum of 1 / sqrt(w) over the edges at a
    W = edge_weights(G)
    valid = np.isfinite(W) & (W > EPS)
    S = np.where(valid, 1 / np.sqrt(np.where(valid, W, 1)), 0).sum(axis=1)
    u, v = np.nonzero(np.triu(valid, 1))
    if len(u) == 0:
        return float("nan")
    return float(np.mean(4 - np.sqrt(W[u, v]) * (S[u] + S[v])))


def finite_bars(D):
    diagram = ripser(np.asarray(D, dtype=float), distance_matrix=True, maxdim=0)["dgms"][0]
    b, d = diagram[:, 0], diagram[:, 1]
    keep = np.isfinite(d) & (d - b > EPS)
    return b[keep], d[keep]


def persistent_entropy(b, d):
    if b.size == 0:
        return 0.0
    p = (d - b) / (d - b).sum()
    return float(-(p * np.log(p)).sum())


def landscape_norms(b, d, n_grid=512):
    if b.size == 0 or not d.max() > b.min():
        return 0.0, 0.0
    t = np.linspace(float(b.min()), float(d.max()), n_grid)
    lam1 = np.maximum(np.minimum(t[None, :] - b[:, None], d[:, None] - t[None, :]), 0.0).max(axis=0)
    return float(np.trapezoid(lam1, t)), float(np.sqrt(np.trapezoid(lam1**2, t)))


def feature_table(df, epoch_length, epoch_shift, corr_threshold, n_epochs=None):
    # one GARCH fit on the index returns of every epoch, so the volatility of an epoch uses later epochs too
    index_price = df.iloc[:, 1:].mean(axis=1)
    df_logreturns = log_returns(df)
    stock_names = df_logreturns.columns[1:].tolist()
    starts = epoch_starts(len(df_logreturns), epoch_length, epoch_shift)

    # price-weighted index (the mean price), its return over the epoch's last epoch_shift days
    index_returns = []
    for i in starts:
        end = i + epoch_length
        index_returns.append(np.log(index_price.iloc[end]) - np.log(index_price.iloc[end - epoch_shift]))
    garch = arch_model(index_returns, vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
    if garch.convergence_flag != 0:
        warnings.warn(
            f"GARCH(1,1) did not converge (flag {garch.convergence_flag}); GARCH_Volatility is unreliable",
            RuntimeWarning,
        )
    volatility = np.asarray(garch.conditional_volatility)
    if n_epochs is not None:
        starts = starts[:n_epochs]

    epoch_dates = []
    markowitz_values = []
    NE_values = []
    CE_values = []
    FRE_values = []
    L1_values = []
    L2_values = []
    PE_values = []
    for count, i in enumerate(starts, start=1):
        if count % 100 == 0 or count == len(starts):
            print(f"  features: epoch {count} of {len(starts)}", flush=True)
        epoch = df_logreturns.iloc[i : i + epoch_length]
        C = epoch.iloc[:, 1:].corr().values
        D = np.sqrt(2 * (1 - C))
        G = mst_threshold_graph(C, D, stock_names, corr_threshold)
        b, d = finite_bars(D)
        L1, L2 = landscape_norms(b, d)
        epoch_dates.append(epoch["Date"].iloc[0])
        markowitz_values.append(markowitz_risk(epoch))
        NE_values.append(network_entropy(G))
        CE_values.append(communication_efficiency(G))
        FRE_values.append(forman_ricci(G))
        L1_values.append(L1)
        L2_values.append(L2)
        PE_values.append(persistent_entropy(b, d))

    n = len(starts)
    dataset = pd.DataFrame()
    dataset["Date"] = epoch_dates
    dataset["Index_Returns"] = index_returns[:n]
    dataset["GARCH_Volatility"] = volatility[:n]
    dataset["Markowitz_Risk"] = markowitz_values
    dataset["Network_Entropy"] = NE_values
    dataset["Communication_Efficiency"] = CE_values
    dataset["Forman_Ricci_Edge"] = FRE_values
    dataset["L1-norm"] = L1_values
    dataset["L2-norm"] = L2_values
    dataset["Persistent_Entropy"] = PE_values
    return dataset
