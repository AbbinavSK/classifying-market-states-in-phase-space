"""Prices, returns, epochs, the index, the VIX, the dated events and the settings behind the caches."""

import hashlib
import json
import os

import numpy as np
import pandas as pd

from config import (
    CACHE_SOURCES,
    CORR_THRESHOLD,
    INDEX_FILE,
    MARKETS,
    RAW_DIR,
    ROOT,
    SCALES,
    VALIDATION_MARKETS,
    VIX_CRISIS,
    VIX_FILE,
    processed_dir,
)

# crisis dates are sell-off troughs or shock days, bubble dates index peaks
EVENTS = [
    ("Dot-com crash", "crisis", "2000-04-14"),
    ("9/11", "crisis", "2001-09-17"),
    ("2002 bear low", "crisis", "2002-07-23"),
    ("Lehman", "crisis", "2008-10-10"),
    ("Flash crash", "crisis", "2010-05-06"),
    ("US downgrade", "crisis", "2011-08-08"),
    ("China devaluation", "crisis", "2015-08-24"),
    ("COVID", "crisis", "2020-03-16"),
    ("Yen carry unwind", "crisis", "2024-08-05"),
    ("Tariff shock", "crisis", "2025-04-07"),
    ("2007 peak", "bubble", "2007-10-09"),
    ("2022 peak", "bubble", "2022-01-03"),
    ("2024 AI peak", "bubble", "2024-07-11"),
]


def price_dates(market):
    dates = pd.to_datetime(
        pd.read_csv(os.path.join(RAW_DIR, MARKETS[market]["prices"]), usecols=[0]).iloc[:, 0], format="%d-%m-%Y"
    )
    return dates[dates >= pd.Timestamp(MARKETS[market].get("first date", dates.iloc[0]))]


def load_prices(market):
    df = pd.read_csv(os.path.join(RAW_DIR, MARKETS[market]["prices"]))
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    return df[df["Date"] >= pd.Timestamp(MARKETS[market].get("first date", df["Date"].iloc[0]))].reset_index(drop=True)


def log_returns(df):
    # built from a dict: adding hundreds of columns one by one fragments the frame
    columns = {"Date": df["Date"]}
    for col in df.columns[1:]:
        columns[col] = np.log(df[col]) - np.log(df[col].shift(1))
    returns = pd.DataFrame(columns).dropna()
    # features.py locates prices by row position, so return row j must come from price rows j and j + 1
    if len(returns) != len(df) - 1:
        raise ValueError(
            f"{len(df) - 1 - len(returns)} return rows have missing prices; the pipeline needs a complete panel"
        )
    return returns


def epoch_starts(n_days, epoch_length, epoch_shift):
    return list(range(0, n_days - epoch_length + 1, epoch_shift))


def load_vix():
    path = os.path.join(RAW_DIR, VIX_FILE)
    if not os.path.exists(path):
        raise RuntimeError(f"{path} is missing: run python -u run.py --download")
    vix = pd.read_csv(path)
    vix["Date"] = pd.to_datetime(vix["Date"], format="%d-%m-%Y")
    return vix


def load_index():
    path = os.path.join(RAW_DIR, INDEX_FILE)
    if not os.path.exists(path):
        raise RuntimeError(f"{path} is missing: run python -u run.py --download")
    table = pd.read_csv(path)
    return pd.to_datetime(table["Date"], format="%d-%m-%Y"), table["Close"].values.astype(float)


def validation_table(eigen, vix):
    close = vix.set_index("Date")["Close"]
    missing = eigen.loc[~eigen["End_Date"].isin(close.index), "End_Date"]
    if len(missing) > 0:
        raise RuntimeError(f"no VIX close on {len(missing)} epoch end dates, first {missing.iloc[0].date()}")
    table = pd.DataFrame()
    table["Date"] = eigen["Date"]
    table["End_Date"] = eigen["End_Date"]
    table["VIX_close"] = close.loc[eigen["End_Date"]].values
    table["VIX_crisis"] = table["VIX_close"] > VIX_CRISIS
    return table


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def cache_params(market, scale):
    path = os.path.join(RAW_DIR, MARKETS[market]["prices"])
    M, shift = SCALES[scale]
    params = {}
    params["prices"] = MARKETS[market]["prices"]
    params["prices sha256"] = file_sha256(path)
    if "first date" in MARKETS[market]:
        params["first date"] = MARKETS[market]["first date"]
    params["index"] = INDEX_FILE
    params["index sha256"] = file_sha256(os.path.join(RAW_DIR, INDEX_FILE))
    params["stocks"] = len(pd.read_csv(path, nrows=0).columns) - 1
    params["M"] = M
    params["shift"] = shift
    params["epochs"] = len(epoch_starts(len(price_dates(market)) - 1, M, shift))
    params["CORR_THRESHOLD"] = CORR_THRESHOLD
    if market in VALIDATION_MARKETS:
        params["vix"] = VIX_FILE
        params["vix sha256"] = file_sha256(os.path.join(RAW_DIR, VIX_FILE))
        params["VIX_CRISIS"] = VIX_CRISIS
    params["source sha256"] = {name: file_sha256(os.path.join(ROOT, name)) for name in CACHE_SOURCES}
    return params


def check_cache_params(market, scale, missing_ok=False):
    path = os.path.join(processed_dir(market, scale), "params.json")
    if not os.path.exists(path):
        if missing_ok:
            return
        raise RuntimeError(f"{path} is missing: run the compute stage for {market} {scale} first")
    with open(path) as f:
        stored = json.load(f)
    current = json.loads(json.dumps(cache_params(market, scale)))
    changed = []
    for key in sorted(set(stored) | set(current)):
        if key == "source sha256":
            for name in CACHE_SOURCES:
                if (stored.get(key) or {}).get(name) != current[key][name]:
                    changed.append(f"the code of {name}")
        elif stored.get(key) != current.get(key):
            changed.append(key)
    if changed:
        raise RuntimeError(
            f"{path}: the caches were written with other settings or code ({', '.join(changed)}); "
            "delete the caches that depend on them (docs/data.md) and params.json, "
            "then run the compute stage"
        )


def write_cache_params(market, scale):
    with open(os.path.join(processed_dir(market, scale), "params.json"), "w") as f:
        json.dump(cache_params(market, scale), f, indent=1)
