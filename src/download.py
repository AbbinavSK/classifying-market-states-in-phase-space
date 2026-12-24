"""The one-off download of data/raw/ (python -u run.py --download); the rules are in docs/data.md."""

import os
import time
from io import StringIO

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from config import (
    AI_CAP_DATE,
    AI_DATA_START,
    AI_LOOKUPS,
    AI_N,
    AI_PLATFORMS,
    AI_PREFILTER_CAP,
    AI_PREFILTER_IPO,
    AI_TIERS,
    DATA_END,
    DATA_START,
    INDEX_FILE,
    INDEX_START,
    MARKETS,
    RAW_DIR,
    SCALES,
    TECH_ERAS,
    TECH_INDUSTRIES,
    TECH_LOOKUPS,
    TECH_N,
    TECH_PREFILTER_IPO,
    VIX_FILE,
)

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NASDAQ_URL = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&download=true"
SECTORS = {
    "Information Technology": "IT",
    "Health Care": "HC",
    "Financials": "FIN",
    "Consumer Discretionary": "CD",
    "Communication Services": "CS",
    "Industrials": "IND",
    "Consumer Staples": "CST",
    "Energy": "ENE",
    "Utilities": "UTL",
    "Real Estate": "RE",
    "Materials": "MAT",
}
BATCH_SIZE = 50
BATCH_ATTEMPTS = 2
TICKER_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 10
TIMEOUT_SECONDS = 30
TRANSIENT_ERRORS = ("RateLimit", "Too Many Requests", "Timeout", "timed out", "Connection")
MAX_ABS_LOG_RETURN = 0.8
STALE_ROW_THRESHOLD = 0.95
ZERO_RETURN_TOLERANCE = 1e-12


def constituents():
    response = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    table = pd.read_html(StringIO(response.text))[0]
    ticker_map = {}
    for _, row in table.iterrows():
        ticker = str(row["Symbol"]).replace(".", "-")
        if row["GICS Sector"] not in SECTORS:
            raise SystemExit(f"unmapped GICS sector {row['GICS Sector']!r}; add it to SECTORS")
        ticker_map[ticker] = f"{SECTORS[row['GICS Sector']]}_{ticker}"
    print(f"found {len(ticker_map)} constituents", flush=True)
    return ticker_map


def close_prices(tickers, start=DATA_START, end=DATA_END):
    end = str((pd.Timestamp(end) + pd.Timedelta(days=1)).date())  # yfinance's end date is exclusive
    for _ in range(BATCH_ATTEMPTS):
        try:
            raw = yf.download(
                tickers=tickers,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                threads=True,
                timeout=TIMEOUT_SECONDS,
            )
        except Exception as exc:
            last = exc
            continue
        if raw is None or raw.empty:
            return pd.DataFrame(columns=tickers), dict(yf.shared._ERRORS)
        close = raw["Close"]
        if isinstance(close, pd.Series):
            close = close.to_frame(name=tickers[0])
        close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
        return close.reindex(columns=tickers), {str(k).upper(): str(v) for k, v in yf.shared._ERRORS.items()}
    print(f"batch failed: {type(last).__name__}", flush=True)
    return None, {}


def failure(close, errors, ticker):
    if close is None:
        return "download_error"
    return "no_close_prices_returned: " + errors.get(ticker.upper(), "")


def download(tickers, start=DATA_START, end=DATA_END):
    resolved, missing = {}, {}
    batches = [tickers[i : i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    for number, batch in enumerate(batches, start=1):
        print(f"batch {number}/{len(batches)}", flush=True)
        close, errors = close_prices(batch, start, end)
        for ticker in batch:
            if close is not None and close[ticker].notna().any():
                resolved[ticker] = close[ticker]
            else:
                missing[ticker] = failure(close, errors, ticker)
    for attempt in range(1, TICKER_ATTEMPTS + 1):
        if not missing:
            break
        print(f"retrying {len(missing)} tickers one at a time (round {attempt}/{TICKER_ATTEMPTS})", flush=True)
        time.sleep(RETRY_WAIT_SECONDS)
        for ticker in list(missing):
            close, errors = close_prices([ticker], start, end)
            if close is not None and close[ticker].notna().any():
                resolved[ticker] = close[ticker]
                del missing[ticker]
            else:
                missing[ticker] = failure(close, errors, ticker)
    transient = {
        t: r for t, r in missing.items() if r.startswith("download_error") or any(m in r for m in TRANSIENT_ERRORS)
    }
    if transient:
        raise SystemExit(
            f"{len(transient)} tickers failed with network or rate-limit errors; wait and run again: {transient}"
        )
    panel = pd.concat([resolved[t] for t in tickers if t in resolved], axis=1)
    return panel.sort_index(), missing


def index_closes(ticker, start=DATA_START, end=DATA_END):
    close = close_prices([ticker], start, end)[0]
    if close is None or close[ticker].isna().all():
        raise SystemExit(f"{ticker}: download failed; wait and run again")
    return close[ticker]


def longest_true_run(flags):
    return flags.apply(lambda column: column.groupby((~column).cumsum()).sum().max())


def screen(prices, start=DATA_START, end=DATA_END):
    sessions = xcals.get_calendar("XNYS", start=start, end=end).sessions.tz_localize(None).normalize()
    prices = prices.loc[start:end]
    # a session with no row is an incomplete response, not a screened date
    absent = sessions.difference(prices.index)
    if len(absent) > 0:
        raise SystemExit(
            f"the download has no row on {len(absent)} NYSE sessions, first {absent[0].date()}; wait and run again"
        )
    prices = prices.loc[prices.index.isin(sessions)].replace([np.inf, -np.inf], np.nan)
    reasons = {}
    nonpositive = (prices <= 0).any(axis=0)
    incomplete = prices.isna().any(axis=0) & ~nonpositive
    reasons.update({c: "nonpositive_price" for c in prices.columns[nonpositive]})
    reasons.update({c: "incomplete_price_history" for c in prices.columns[incomplete]})
    prices = prices.loc[:, ~(nonpositive | incomplete)]

    zero_share = (np.log(prices).diff().abs() < ZERO_RETURN_TOLERANCE).mean(axis=1)
    prices = prices.loc[~zero_share.ge(STALE_ROW_THRESHOLD)]

    returns = np.log(prices).diff().iloc[1:]
    jump = ~returns.abs().le(MAX_ABS_LOG_RETURN).all(axis=0)
    reasons.update({c: f"absolute_log_return_above_{MAX_ABS_LOG_RETURN}" for c in prices.columns[jump]})
    prices = prices.loc[:, ~jump]

    returns = np.log(prices).diff().iloc[1:]
    shortest = min(M for M, _ in SCALES.values())
    flat = ~longest_true_run(returns.abs().lt(ZERO_RETURN_TOLERANCE)).lt(shortest)
    reasons.update({c: "flat_price_run" for c in prices.columns[flat]})
    return prices.loc[:, ~flat], reasons


def write_closes(series, path):
    table = pd.DataFrame()
    table["Date"] = series.index.strftime("%d-%m-%Y")
    table["Close"] = series.values
    table.to_csv(path, index=False)
    print(f"wrote {path}: {len(table)} rows", flush=True)


def write_panel(panel, columns, market):
    panel = panel[sorted(panel.columns, key=lambda t: columns[t])]
    out = panel.rename(columns=columns).reset_index(drop=True)
    out.insert(0, "Date", panel.index.strftime("%d-%m-%Y"))
    assert not out.isna().any().any()
    name = f"{market}_ClosingPrice_{len(panel.columns)}.csv"
    out.to_csv(os.path.join(RAW_DIR, name), index=False)
    if name != MARKETS[market]["prices"]:
        print(f"note: config.MARKETS reads {MARKETS[market]['prices']}; set it to {name}", flush=True)
    print(
        f"wrote {name}: {len(panel.columns)} stocks, {len(panel)} days, {panel.index[0].date()} to "
        f"{panel.index[-1].date()}",
        flush=True,
    )
    return name


def sp500():
    ticker_map = constituents()
    raw, missing = download(list(ticker_map))
    panel, reasons = screen(raw)
    reasons.update(missing)

    universe = pd.DataFrame()
    universe["ticker"] = list(ticker_map)
    universe["column"] = [ticker_map[t] for t in ticker_map]
    universe["included"] = [t in panel.columns for t in ticker_map]
    universe["reason"] = [reasons.get(t, "") for t in ticker_map]

    assert len(panel.columns) == int(universe["included"].sum())
    name = write_panel(panel, ticker_map, "SP500")
    universe.to_csv(os.path.join(RAW_DIR, "SP500_universe.csv"), index=False)
    print(f"dropped {len(ticker_map) - len(panel.columns)} of {len(ticker_map)} constituents", flush=True)
    return name


def from_universe(market, start, end=DATA_END):
    # Yahoo revises adjusted closes as later dividends are added, so the panel can differ slightly from the results
    universe = pd.read_csv(os.path.join(RAW_DIR, f"{market}_universe.csv"))
    kept = universe[universe["included"]]
    names = kept["column"] if "column" in kept.columns else kept["tier"] + "_" + kept["ticker"]
    columns = dict(zip(kept["ticker"], names))
    raw, missing = download(list(columns), start, end)
    panel, reasons = screen(raw, start, end)
    reasons.update(missing)
    # the record fixes the sample, so a lost ticker stops the rebuild
    lost = sorted(set(columns) - set(panel.columns))
    if lost:
        detail = "; ".join(f"{ticker}: {reasons.get(ticker, 'dropped by the screen')}" for ticker in lost)
        raise SystemExit(
            f"{market}: {len(lost)} of the {len(columns)} tickers {market}_universe.csv includes are "
            f"missing or no longer pass, so the panel would not be the published sample; nothing was "
            f"written. Wait and run again, or ask the authors for the prices. {detail}"
        )
    assert list(sorted(panel.columns)) == sorted(columns)
    return write_panel(panel, columns, market)


def write_index():
    sessions = xcals.get_calendar("XNYS", start=INDEX_START, end=DATA_END).sessions.tz_localize(None).normalize()
    index = index_closes("^GSPC", INDEX_START, DATA_END).reindex(sessions)
    assert not index.isna().any(), "^GSPC has no close on some NYSE sessions"
    write_closes(index, os.path.join(RAW_DIR, INDEX_FILE))


def ai_candidates(ipo_year=AI_PREFILTER_IPO):
    try:
        response = requests.get(NASDAQ_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        table = pd.DataFrame(response.json()["data"]["rows"])
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Nasdaq screener: {type(exc).__name__}; wait and run again")
    symbols = table["symbol"].astype(str).str.strip()
    cap = pd.to_numeric(table["marketCap"], errors="coerce")
    ipo = pd.to_numeric(table["ipoyear"], errors="coerce")
    # ^ marks preferreds; / marks share classes, which Yahoo writes with -
    keep = ~symbols.str.contains(r"[\^ ]") & (cap >= AI_PREFILTER_CAP) & (ipo.isna() | (ipo <= ipo_year))
    candidates = pd.DataFrame()
    candidates["ticker"] = symbols[keep].str.replace("/", "-").values
    candidates["name"] = table.loc[keep, "name"].values
    candidates["country"] = table.loc[keep, "country"].values
    candidates["cap_now"] = cap[keep].values
    candidates["ipo_year"] = ipo[keep].values
    print(f"Nasdaq screener: {len(table)} rows, {len(candidates)} candidates after the prefilter", flush=True)
    return candidates


def transient(exc, ticker):
    if any(marker in f"{type(exc).__name__} {exc}" for marker in TRANSIENT_ERRORS):
        raise SystemExit(f"{ticker}: {type(exc).__name__}; wait and run again")


def ai_profile(ticker):
    try:
        info = yf.Ticker(ticker).info
    except Exception as exc:
        transient(exc, ticker)
        info = {}
    return {
        "industry": info.get("industry") or "",
        "long_name": info.get("longName") or "",
        "quote_type": info.get("quoteType") or "",
    }


def ai_tier(ticker, industry):
    if ticker in AI_PLATFORMS:
        return "CORE"
    for tier, industries in AI_TIERS.items():
        if industry in industries:
            return tier
    return ""


def ai_size(ticker):
    # the first share count after AI_CAP_DATE when none is earlier: a renamed ticker such as META has none
    day = pd.Timestamp(AI_CAP_DATE)
    try:
        stock = yf.Ticker(ticker)
        shares = stock.get_shares_full(start=str((day - pd.DateOffset(months=6)).date()))
        history = stock.history(
            start=str(day.replace(day=1).date()), end=str((day + pd.Timedelta(days=1)).date()), auto_adjust=False
        )
        splits = stock.splits
    except Exception as exc:
        transient(exc, ticker)
        return {"shares": np.nan, "close_2020": np.nan, "cap_2020": np.nan, "dollar_volume_2020": np.nan}
    count = np.nan
    if shares is not None and len(shares):
        shares.index = pd.DatetimeIndex(shares.index).tz_localize(None)
        before = shares[shares.index <= day]
        count = float(before.iloc[-1]) if len(before) else float(shares.iloc[0])
    close = volume = np.nan
    if len(history):
        # Yahoo's Close is adjusted for later splits; the product of those splits gives the close of the day
        later = splits[pd.DatetimeIndex(splits.index).tz_localize(None) > day] if len(splits) else splits
        close = float(history["Close"].iloc[-1]) * float(np.prod(later.values))
        volume = float((history["Close"] * history["Volume"]).mean())
    return {"shares": count, "close_2020": close, "cap_2020": count * close, "dollar_volume_2020": volume}


def top_n(tickers, values, n):
    if len(tickers) < n:
        raise ValueError(f"only {len(tickers)} candidates pass, AI_N is {n}")
    ranked = sorted(tickers, key=lambda t: (-values[t], t))
    return ranked[:n], ranked[n:]


def recorded_profiles(record, fetch=ai_profile):
    # Yahoo is asked only for the candidates in the rule, whose long names the share-class check needs
    profiles = {}
    for row in record.itertuples():
        industry = row.industry if isinstance(row.industry, str) else ""
        if row.reason == "not_equity":
            profiles[row.ticker] = {"industry": industry, "long_name": "", "quote_type": "OTHER"}
        elif ai_tier(row.ticker, industry):
            profiles[row.ticker] = {**fetch(row.ticker), "industry": industry}
        else:
            profiles[row.ticker] = {"industry": industry, "long_name": row.name, "quote_type": "EQUITY"}
    return profiles


def ai_reapply():
    record = pd.read_csv(os.path.join(RAW_DIR, "AI_universe.csv"))
    ai(record[["ticker", "name", "country"]], recorded_profiles(record))


def ai(candidates=None, recorded=None):
    candidates = ai_candidates() if candidates is None else candidates
    tickers = list(candidates["ticker"])
    lookups = pd.read_pickle(AI_LOOKUPS) if os.path.exists(AI_LOOKUPS) else {"profiles": {}, "sizes": {}}
    profiles, sizes = lookups["profiles"], lookups["sizes"]
    for ticker, profile in (recorded or {}).items():
        profiles.setdefault(ticker, profile)
    print(f"reused {len(profiles)} profiles and {len(sizes)} sizes from {AI_LOOKUPS}", flush=True)
    try:
        for count, ticker in enumerate(tickers, start=1):
            if count % 100 == 0 or count == len(tickers):
                print(f"  profiles: {count} of {len(tickers)}", flush=True)
            if ticker not in profiles:
                profiles[ticker] = ai_profile(ticker)
        tiers = {t: ai_tier(t, profiles[t]["industry"]) for t in tickers}

        reasons, sized = {}, []
        for ticker in tickers:
            profile = profiles[ticker]
            if profile["quote_type"] not in ("EQUITY", ""):
                reasons[ticker] = "not_equity"
            elif not profile["industry"] and ticker not in AI_PLATFORMS:
                reasons[ticker] = "no_industry"
            elif not tiers[ticker]:
                reasons[ticker] = "industry_not_in_rule"
            else:
                if ticker not in sizes:
                    sizes[ticker] = ai_size(ticker)
                sized.append(ticker)
                if np.isnan(sizes[ticker]["dollar_volume_2020"]):
                    reasons[ticker] = "no_dollar_volume_2020"
    finally:
        # kept until the panel is written, so a stop here or in the price download loses no lookup
        os.makedirs(os.path.dirname(AI_LOOKUPS), exist_ok=True)
        pd.to_pickle(lookups, AI_LOOKUPS)
        print(f"saved {len(profiles)} profiles and {len(sizes)} sizes to {AI_LOOKUPS}", flush=True)
    print(f"sized {len(sized)} tickers in the rule's industries", flush=True)

    chosen = [t for t in tickers if t not in reasons]
    raw, missing = download(chosen)
    panel, screened = screen(raw, AI_DATA_START)
    reasons.update(missing)
    reasons.update(screened)
    # after the screen, as in tech_choose
    companies = {}
    for ticker in panel.columns:
        if profiles[ticker]["long_name"]:
            companies.setdefault(profiles[ticker]["long_name"], []).append(ticker)
    for classes in companies.values():
        named = [t for t in classes if t in AI_PLATFORMS]
        keep = named[0] if named else max(classes, key=lambda t: sizes[t]["dollar_volume_2020"])
        for ticker in classes:
            if ticker != keep:
                reasons[ticker] = "duplicate_share_class"
    passed = [t for t in panel.columns if t not in reasons]
    kept, below = top_n(passed, {t: sizes[t]["dollar_volume_2020"] for t in passed}, AI_N)
    reasons.update({t: "below_top_n" for t in below})
    panel = panel[kept]

    universe = pd.DataFrame()
    universe["ticker"] = tickers
    universe["name"] = candidates["name"].values
    universe["country"] = candidates["country"].values
    universe["industry"] = [profiles[t]["industry"] for t in tickers]
    universe["tier"] = [tiers[t] for t in tickers]
    for column in ["shares", "close_2020", "cap_2020", "dollar_volume_2020"]:
        universe[column] = [sizes[t][column] if t in sized else np.nan for t in tickers]
    universe["included"] = [t in panel.columns for t in tickers]
    universe["reason"] = [reasons.get(t, "") for t in tickers]

    assert len(panel.columns) == int(universe["included"].sum())
    write_panel(panel, {t: f"{tiers[t]}_{t}" for t in panel.columns}, "AI")
    universe.to_csv(os.path.join(RAW_DIR, "AI_universe.csv"), index=False)
    if os.path.exists(AI_LOOKUPS):
        os.remove(AI_LOOKUPS)
    print(
        f"the {len(panel.columns)} most traded of the {len(kept) + len(below)} stocks that passed the screen "
        f"({len(chosen)} chosen by the rule)",
        flush=True,
    )


def tech_choose(table, n):
    reasons = {}
    for _, row in table.iterrows():
        if row["quote_type"] not in ("EQUITY", ""):
            reasons[row["ticker"]] = "not_equity"
        elif row["industry"] not in TECH_INDUSTRIES:
            reasons[row["ticker"]] = "industry_not_in_rule"
        elif isinstance(row["reason"], str) and row["reason"]:
            reasons[row["ticker"]] = row["reason"]
        elif np.isnan(row["dollar_volume"]):
            reasons[row["ticker"]] = "no_dollar_volume"
    left = table[~table["ticker"].isin(reasons)].sort_values(["dollar_volume", "ticker"], ascending=[False, True])
    company = left["long_name"].where(left["long_name"] != "", left["ticker"])
    for ticker, duplicate in zip(left["ticker"], company.duplicated()):
        if duplicate:
            reasons[ticker] = "duplicate_share_class"
    left = left[~left["ticker"].isin(reasons)]
    if len(left) < n:
        raise ValueError(f"only {len(left)} candidates pass, TECH_N is {n}")
    for ticker in left["ticker"].iloc[n:]:
        reasons[ticker] = "below_top_n"
    return reasons


def tech_dollar_volume(ticker, start):
    # close and volume before dividend adjustment, so splits cancel
    month = (pd.Timestamp(start) - pd.DateOffset(months=1)).replace(day=1)
    try:
        history = yf.Ticker(ticker).history(
            start=str(month.date()), end=str(pd.Timestamp(start).replace(day=1).date()), auto_adjust=False
        )
    except Exception as exc:
        transient(exc, ticker)
        return np.nan
    return float((history["Close"] * history["Volume"]).mean()) if len(history) else np.nan


def tech(market):
    start, end = TECH_ERAS[market]
    candidates = ai_candidates(TECH_PREFILTER_IPO[market])
    tickers = list(candidates["ticker"])
    lookups = pd.read_pickle(TECH_LOOKUPS) if os.path.exists(TECH_LOOKUPS) else {"profiles": {}}
    profiles = lookups["profiles"]
    volumes = lookups.setdefault(f"{market} volumes", {})
    print(f"reused {len(profiles)} profiles and {len(volumes)} dollar volumes from {TECH_LOOKUPS}", flush=True)
    try:
        for count, ticker in enumerate(tickers, start=1):
            if count % 100 == 0 or count == len(tickers):
                print(f"  profiles: {count} of {len(tickers)}", flush=True)
            if ticker not in profiles:
                profiles[ticker] = ai_profile(ticker)
        rule = [
            t
            for t in tickers
            if profiles[t]["industry"] in TECH_INDUSTRIES and profiles[t]["quote_type"] in ("EQUITY", "")
        ]
        raw, missing = download(rule, start, end)
        panel, screened = screen(raw, start, end)
        for ticker in panel.columns:
            if ticker not in volumes:
                volumes[ticker] = tech_dollar_volume(ticker, start)
    finally:
        os.makedirs(os.path.dirname(TECH_LOOKUPS), exist_ok=True)
        pd.to_pickle(lookups, TECH_LOOKUPS)
        print(f"saved {len(profiles)} profiles and {len(volumes)} dollar volumes to {TECH_LOOKUPS}", flush=True)
    screened.update(missing)

    table = pd.DataFrame()
    table["ticker"] = tickers
    table["industry"] = [profiles[t]["industry"] for t in tickers]
    table["long_name"] = [profiles[t]["long_name"] for t in tickers]
    table["quote_type"] = [profiles[t]["quote_type"] for t in tickers]
    table["dollar_volume"] = [volumes.get(t, np.nan) if t in panel.columns else np.nan for t in tickers]
    table["reason"] = [screened.get(t, "") for t in tickers]
    reasons = tech_choose(table, TECH_N)
    chosen = [t for t in panel.columns if t not in reasons]

    universe = pd.DataFrame()
    universe["ticker"] = tickers
    universe["name"] = candidates["name"].values
    universe["country"] = candidates["country"].values
    universe["industry"] = table["industry"].values
    universe["dollar_volume"] = table["dollar_volume"].values
    universe["column"] = [f"TECH_{t}" for t in tickers]
    universe["included"] = [t in chosen for t in tickers]
    universe["reason"] = [reasons.get(t, "") for t in tickers]
    assert len(chosen) == TECH_N == int(universe["included"].sum())
    write_panel(panel[chosen], {t: f"TECH_{t}" for t in chosen}, market)
    universe.to_csv(os.path.join(RAW_DIR, f"{market}_universe.csv"), index=False)
    print(f"{market}: {TECH_N} of {len(rule)} candidates in the rule's industries chosen", flush=True)


def market_panel(market, start, build, end=DATA_END):
    prices = MARKETS[market]["prices"]
    if os.path.exists(os.path.join(RAW_DIR, prices)):
        print("kept", prices, flush=True)
        return prices
    if os.path.exists(os.path.join(RAW_DIR, f"{market}_universe.csv")):
        print(f"{prices} is missing: the tickers of {market}_universe.csv", flush=True)
        return from_universe(market, start, end)
    return build()


def main():
    market_panel("SP500", DATA_START, sp500)
    if os.path.exists(os.path.join(RAW_DIR, INDEX_FILE)):
        print("kept", INDEX_FILE, flush=True)
    else:
        write_index()
    if os.path.exists(os.path.join(RAW_DIR, VIX_FILE)):
        print("kept", VIX_FILE, flush=True)
    else:
        write_closes(index_closes("^VIX").dropna(), os.path.join(RAW_DIR, VIX_FILE))
    market_panel("AI", AI_DATA_START, ai)
    for market in TECH_ERAS:
        market_panel(market, TECH_ERAS[market][0], lambda market=market: tech(market), TECH_ERAS[market][1])
    if os.path.exists(TECH_LOOKUPS):
        os.remove(TECH_LOOKUPS)
