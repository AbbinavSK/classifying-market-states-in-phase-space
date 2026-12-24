"""Eigen-entropies of correlation matrices, the epoch table and the phase-space coordinates."""

import numpy as np
import pandas as pd

from config import CLIP
from src.data import epoch_starts


def eigen_entropy(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("eigen_entropy: the matrix has missing or infinite values")
    eigenvalues, eigenvectors = np.linalg.eigh(np.square(matrix))
    order = np.argsort(eigenvalues)
    if len(order) > 1 and eigenvalues[order[-1]] - eigenvalues[order[-2]] <= 1e-10 * abs(eigenvalues[order[-1]]):
        raise ValueError("eigen_entropy: the top eigenvalue is not unique, so the top eigenvector is not defined")
    top = eigenvectors[:, order[-1]]
    total = np.sum(top)
    if np.any(top * np.sign(total) < -1e-10 * np.max(np.abs(top))) or total == 0:
        raise ValueError("eigen_entropy: the top eigenvector has weights of both signs")
    # eigh's sign is arbitrary, and C o C is non-negative, so the Perron vector has one sign up to rounding
    P = top / total
    if np.any(P < 0):
        P = np.maximum(P, 0)
        P = P / np.sum(P)
    present = P > 0
    return -np.sum(P[present] * np.log(P[present]))


def market_group_split(correlation_matrix):
    eigenvalues, eigenvectors = np.linalg.eigh(correlation_matrix)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    v_max = eigenvectors[:, 0].reshape(-1, 1)
    Cm = eigenvalues[0] * np.dot(v_max, v_max.T)
    # C = sum of lambda_i v_i v_i^T, so the rest of the spectrum is C - Cm
    return Cm, correlation_matrix - Cm


def eigen_entropy_epochs(df_logreturns, epoch_length, epoch_shift):
    dates = []
    end_dates = []
    mu_values = []
    lambda_values = []
    H_values = []
    Hm_values = []
    Hgr_values = []
    for i in epoch_starts(len(df_logreturns), epoch_length, epoch_shift):
        epoch = df_logreturns.iloc[i : i + epoch_length]
        C = epoch.iloc[:, 1:].corr().values
        n = C.shape[0]
        Cm, Cgr = market_group_split(C)
        dates.append(epoch["Date"].iloc[0])
        end_dates.append(epoch["Date"].iloc[-1])
        mu_values.append((np.sum(C) - np.trace(C)) / (n * (n - 1)))
        lambda_values.append(np.trace(Cm))
        H_values.append(eigen_entropy(C))
        Hm_values.append(eigen_entropy(Cm))
        Hgr_values.append(eigen_entropy(Cgr))

    df = pd.DataFrame()
    df["Date"] = dates
    df["End_Date"] = end_dates
    df["mu"] = mu_values
    df["lambda_1"] = lambda_values
    df["H"] = H_values
    df["Hm"] = Hm_values
    df["Hgr"] = Hgr_values
    df["H_minus_Hm"] = df["H"] - df["Hm"]
    df["H_minus_Hgr"] = df["H"] - df["Hgr"]
    df["x"] = np.abs(df["H_minus_Hm"])
    df["y"] = np.abs(df["H_minus_Hgr"])
    return df


def phase_coordinates(table):
    u = np.log10(np.maximum(table["x"].values, CLIP))
    v = np.log10(np.maximum(table["y"].values, CLIP))
    return np.column_stack([u, v])
