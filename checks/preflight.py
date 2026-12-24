"""Preflight: the inputs, the package pins and the output folders, before a run (docs/data.md)."""

import os
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import INDEX_FILE, MARKETS, PROCESSED_DIR, RAW_DIR, RESULTS_DIR, ROOT, SCALES, VALIDATION_MARKETS, VIX_FILE
from src.data import epoch_starts, price_dates

CHUNK_ROWS = 500  # rows of a price file read at a time


def report(failures, name, ok, detail):
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        failures.append(name)


def pins():
    pinned = []
    with open(os.path.join(ROOT, "requirements.txt")) as f:
        for line in f:
            line = line.strip()
            if "==" in line and not line.startswith(("#", "-")):
                name, pin = line.split("==")
                pinned.append((name.strip(), pin.strip()))
    return pinned


def installed_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def dates_of(name):
    return pd.to_datetime(pd.read_csv(os.path.join(RAW_DIR, name), usecols=["Date"])["Date"], format="%d-%m-%Y")


def closes_of(name):
    table = pd.read_csv(os.path.join(RAW_DIR, name))
    return pd.Series(table["Close"].values.astype(float), index=pd.to_datetime(table["Date"], format="%d-%m-%Y"))


def bad_prices(name):
    bad = 0
    for chunk in pd.read_csv(os.path.join(RAW_DIR, name), chunksize=CHUNK_ROWS):
        values = chunk.iloc[:, 1:].to_numpy(dtype=float)
        bad += int(np.sum(~np.isfinite(values) | (values <= 0)))
    return bad


def universe_columns(market):
    path = os.path.join(RAW_DIR, f"{market}_universe.csv")
    if not os.path.exists(path):
        return None
    universe = pd.read_csv(path)
    kept = universe[universe["included"]]
    return sorted(kept["column"] if "column" in kept.columns else kept["tier"] + "_" + kept["ticker"])


def epoch_end_dates(market, scale):
    dates = price_dates(market).reset_index(drop=True)
    M, shift = SCALES[scale]
    return pd.DatetimeIndex([dates.iloc[start + M] for start in epoch_starts(len(dates) - 1, M, shift)])


def run_checks():
    failures = []
    print("preflight", flush=True)
    files = [MARKETS[market]["prices"] for market in MARKETS] + [INDEX_FILE, VIX_FILE]
    for name in files:
        path = os.path.join(RAW_DIR, name)
        report(failures, f"data/raw/{name} exists", os.path.exists(path), path)
    if all(os.path.exists(os.path.join(RAW_DIR, name)) for name in files):
        for name in files:
            dates = dates_of(name)
            ok = dates.is_unique and dates.is_monotonic_increasing
            report(failures, f"{name} dates unique and in time order", ok, f"{len(dates)} rows")
        index = closes_of(INDEX_FILE)
        vix = closes_of(VIX_FILE)
        for market in MARKETS:
            name = MARKETS[market]["prices"]
            bad = bad_prices(name)
            report(failures, f"{name} prices finite and positive", bad == 0, f"{bad} bad values")
            expected = universe_columns(market)
            if expected is not None:
                columns = sorted(pd.read_csv(os.path.join(RAW_DIR, name), nrows=0).columns[1:])
                ok = columns == expected
                report(
                    failures,
                    f"{name} columns are those {market}_universe.csv includes",
                    ok,
                    f"{len(columns)} columns, {len(expected)} included"
                    + ("" if ok else f", differing: {sorted(set(columns) ^ set(expected))[:5]}"),
                )
            dates = dates_of(name)
            closes = index.reindex(dates)
            bad = int(np.sum(~np.isfinite(closes.values) | (closes.values <= 0)))
            first = f", first {dates[~(closes.values > 0)].iloc[0].date()}" if bad else ""
            report(
                failures,
                f"{INDEX_FILE} has a close on every {market} date",
                bad == 0,
                f"{bad} missing or invalid{first}",
            )
            if market in VALIDATION_MARKETS:
                for scale in SCALES:
                    ends = epoch_end_dates(market, scale)
                    closes = vix.reindex(ends)
                    lost = ends[~np.isfinite(closes.values)]
                    first = f", first {lost[0].date()}" if len(lost) else ""
                    report(
                        failures,
                        f"VIX close on every {market} {scale} epoch end",
                        len(lost) == 0,
                        f"{len(ends)} epochs, {len(lost)} without{first}",
                    )

    for name, pin in pins():
        installed = installed_version(name)
        report(failures, f"{name}=={pin}", installed == pin, f"installed {installed}")

    for folder in [PROCESSED_DIR, RESULTS_DIR]:
        try:
            os.makedirs(folder, exist_ok=True)
            with tempfile.TemporaryFile(dir=folder):
                pass
            ok = True
            detail = folder
        except OSError as error:
            ok = False
            detail = f"{folder}: {error}"
        report(failures, f"{os.path.relpath(folder, ROOT).replace(os.sep, '/')}/ writable", ok, detail)
    return failures


def main():
    failures = run_checks()
    if failures:
        print(f"preflight FAILED: {len(failures)} checks: {failures}", flush=True)
        sys.exit(1)
    print("preflight passed", flush=True)


if __name__ == "__main__":
    main()
