"""Market data: prices (Yahoo via yfinance), the 10Y Treasury (FRED), regression
betas and the live snapshot used by --live. Pulls are point-in-time and cached."""

import io
import urllib.request
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .config import BENCHMARK


def download_prices(tickers, start, end):
    """daily unadjusted close (for P/E) and adjusted close (for returns/beta).
    end is exclusive in yfinance, so pass as_of + 1 day."""
    import yfinance as yf
    raw = yf.download(tickers, start=start, end=end, interval="1d", auto_adjust=False,
                      progress=False, group_by="column")
    close, adj = raw["Close"], raw["Adj Close"]
    if isinstance(close, pd.Series):
        close, adj = close.to_frame(tickers[0]), adj.to_frame(tickers[0])
    return close.dropna(how="all"), adj.dropna(how="all")


def price_on(close, ticker, as_of):
    s = close[ticker].dropna()
    s = s[s.index <= pd.Timestamp(as_of)]
    return float(s.iloc[-1]) if len(s) else None


def regression_beta(adj, ticker, as_of, years=5, freq="ME", benchmark=BENCHMARK):
    """OLS slope of stock returns on index returns over the window ending as_of.
    freq 'ME' = month-end (5Y monthly is the most common published convention),
    'W-FRI' = weekly."""
    start = pd.Timestamp(as_of) - pd.DateOffset(years=years)
    px = adj[[ticker, benchmark]].dropna()
    px = px[(px.index > start) & (px.index <= pd.Timestamp(as_of))].resample(freq).last()
    rets = px.pct_change().dropna()
    if len(rets) < 20:
        return None
    slope, _ = np.polyfit(rets[benchmark], rets[ticker], 1)
    return float(slope)


def fred_10y(as_of):
    """last DGS10 observation strictly before as_of (the as-of day's close isn't
    published until after the close)."""
    start = (date.fromisoformat(as_of) - timedelta(days=14)).isoformat()
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10&cosd={start}&coed={as_of}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        df = pd.read_csv(io.StringIO(resp.read().decode()))
    df.columns = ["date", "value"]
    df = df[pd.to_numeric(df["value"], errors="coerce").notna() & (df["date"] < as_of)]
    return {"date": df["date"].iloc[-1], "rate": float(df["value"].iloc[-1]) / 100}


def fetch_live_snapshot(ticker):
    """today's market data via yfinance (only used with --live). None on failure."""
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if not price or not info.get("marketCap"):
            return None

        def m(key):
            return info.get(key) / 1e6 if info.get(key) else None

        return {k: v for k, v in {
            "name": info.get("longName", ticker), "price": price,
            "shares_out": m("sharesOutstanding"), "market_cap": m("marketCap"),
            "beta": info.get("beta"), "total_debt": m("totalDebt"), "cash_and_sti": m("totalCash"),
            "trailing_pe": info.get("trailingPE"), "forward_pe": info.get("forwardPE"),
            "ev_ebitda": info.get("enterpriseToEbitda"),
            "price_to_sales": info.get("priceToSalesTrailing12Months"),
            "enterprise_value": m("enterpriseValue"), "ebitda_ttm": m("ebitda"),
        }.items() if v is not None}
    except Exception as e:
        print(f"  [yfinance] {ticker} live pull failed ({type(e).__name__}) - using snapshot")
        return None
