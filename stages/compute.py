"""Compute: the caches of data/processed/, the only stage that writes them; outputs in docs/data.md."""

# %%
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import CORR_THRESHOLD, SCALES, VALIDATION_MARKETS, processed_dir
from src.data import check_cache_params, load_prices, load_vix, log_returns, validation_table, write_cache_params
from src.eigen import eigen_entropy_epochs
from src.features import feature_table

CACHES = ["eigen.csv", "validation.csv", "metrics.csv"]


def run(market, scale):
    M, shift = SCALES[scale]
    out = processed_dir(market, scale)
    os.makedirs(out, exist_ok=True)
    # caches without params.json are of unknown settings and code
    if not os.path.exists(os.path.join(out, "params.json")):
        unstamped = [name for name in CACHES if os.path.exists(os.path.join(out, name))]
        if unstamped:
            raise RuntimeError(
                f"{out}: {', '.join(unstamped)} exist without params.json, so their settings are "
                "unknown; delete them and run the compute stage"
            )
    check_cache_params(market, scale, missing_ok=True)

    df_prices = load_prices(market)
    returns = log_returns(df_prices)

    path = os.path.join(out, "eigen.csv")
    if os.path.exists(path):
        print("loaded", path, flush=True)
    else:
        eigen_entropy_epochs(returns, M, shift).to_csv(path, index=False, date_format="%Y-%m-%d")
        print("wrote", path, flush=True)

    path = os.path.join(out, "validation.csv")
    if market in VALIDATION_MARKETS:
        if os.path.exists(path):
            print("loaded", path, flush=True)
        else:
            eigen = pd.read_csv(os.path.join(out, "eigen.csv"), parse_dates=["Date", "End_Date"])
            validation = validation_table(eigen, load_vix())
            validation.to_csv(path, index=False, date_format="%Y-%m-%d")
            print("wrote", path, flush=True)

    path = os.path.join(out, "metrics.csv")
    if os.path.exists(path):
        print("loaded", path, flush=True)
    else:
        feature_table(df_prices, M, shift, CORR_THRESHOLD).to_csv(path, index=False, date_format="%Y-%m-%d")
        print("wrote", path, flush=True)

    write_cache_params(market, scale)


# %%
if __name__ == "__main__":
    run("SP500", "1M")
