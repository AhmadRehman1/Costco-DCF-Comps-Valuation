"""Relative valuation.

1. retail peers (WMT, TGT, BJ, KR): multiples from the market snapshot, premium
   to the median, and the COST price each peer multiple implies
2. point-in-time peer table (SEC TTM fundamentals + Yahoo close on AS_OF_DATE)
   for the retail peers *and* a set of high-quality compounders (PG, KO, PEP,
   MCD, HD), plus a P/E-vs-growth regression across all nine
3. COST's own 10-year P/E band, from monthly closes and the TTM diluted EPS that
   was actually known at each month-end
"""

import numpy as np
import pandas as pd

MULTIPLES = ["P/E", "EV/EBITDA", "P/S"]


def retail_comps(target_ticker, target, peers):
    rows = []
    for t, d in [(target_ticker, target)] + list(peers.items()):
        rows.append({"Ticker": t, "Company": d.get("name", t), "Price": d["price"], "P/E": d["trailing_pe"],
                     "EV/EBITDA": d["ev_ebitda"], "P/S": d["price_to_sales"]})
    df = pd.DataFrame(rows).set_index("Ticker")
    peer_df = df.loc[list(peers)]
    med = peer_df[MULTIPLES].median()
    prem = {m: df.loc[target_ticker, m] / med[m] - 1 for m in MULTIPLES}
    return {"table": df, "peer_median": med, "peer_mean": peer_df[MULTIPLES].mean(), "premium_vs_median": prem,
            "peer_quartiles": peer_df[MULTIPLES].quantile([0.25, 0.5, 0.75])}


def implied_prices_from_multiples(target, shares, net_debt, eps, revenue_ttm, quartiles):
    """COST price at the peer 25th / 50th / 75th percentile multiple."""
    ebitda = target["ebitda_ttm"]
    out = {}
    for q in quartiles.index:
        pe, ev_eb, ps = quartiles.loc[q, "P/E"], quartiles.loc[q, "EV/EBITDA"], quartiles.loc[q, "P/S"]
        out[q] = {"P/E": pe * eps, "EV/EBITDA": (ev_eb * ebitda - net_debt) / shares,
                  "P/S": ps * revenue_ttm / shares}
    return pd.DataFrame(out).T.rename_axis("Peer percentile")


def point_in_time_table(peer_fund, close, as_of, retail, compounders, target_ticker):
    """P/E and P/S built from SEC TTM numbers and the as-of close - consistent
    across every company, unlike mixing data-provider snapshots."""
    rows = []
    for _, r in peer_fund.iterrows():
        t = r["ticker"]
        s = close[t].dropna()
        px = float(s[s.index <= pd.Timestamp(as_of)].iloc[-1])
        mcap = px * r["shares_m"]
        rows.append({"Ticker": t, "Group": "Target" if t == target_ticker else
                     ("Retail peer" if t in retail else "Compounder"),
                     "Price": px, "Market cap ($M)": mcap, "Revenue growth": r["revenue_growth"],
                     "Operating margin": r["operating_income_ttm"] / r["revenue_ttm"],
                     "P/E": mcap / r["net_income_ttm"], "P/S": mcap / r["revenue_ttm"],
                     "TTM to": r["period_end"]})
    return pd.DataFrame(rows).set_index("Ticker")


def pe_growth_regression(pit, target_ticker):
    """P/E = a + b * revenue growth across the nine peers, then COST's fitted P/E.
    nine points is a small sample - this is a sanity check on whether growth
    alone explains the premium, not a pricing model."""
    peers = pit.drop(index=target_ticker)
    x, y = peers["Revenue growth"].values, peers["P/E"].values
    b, a = np.polyfit(x, y, 1)
    fitted = a + b * x
    r2 = 1 - ((y - fitted) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    cost_g = pit.loc[target_ticker, "Revenue growth"]
    return {"intercept": a, "slope": b, "r2": r2, "cost_growth": cost_g, "cost_fitted_pe": a + b * cost_g,
            "cost_actual_pe": pit.loc[target_ticker, "P/E"]}


def pe_history(close, eps, ticker, as_of):
    """monthly P/E with the EPS that was public at each month-end."""
    px = close[ticker].dropna()
    px = px[px.index <= pd.Timestamp(as_of)].resample("ME").last()
    e = eps.copy()
    e.index = pd.to_datetime(e.index)
    e = e[e.index.isin(px.index)]
    df = pd.DataFrame({"price": px, "eps_ttm": e}).dropna()
    # the as-of date itself (mid-month) as the final point
    last_px = float(close[ticker].dropna()[lambda s: s.index <= pd.Timestamp(as_of)].iloc[-1])
    df.loc[pd.Timestamp(as_of)] = [last_px, float(eps.iloc[-1])]
    df["pe"] = df["price"] / df["eps_ttm"]
    return df


def pe_band_stats(hist, years=10):
    start = hist.index.max() - pd.DateOffset(years=years)
    h = hist[hist.index > start]
    current = h["pe"].iloc[-1]
    return {"years": years, "current": current, "min": h["pe"].min(), "p25": h["pe"].quantile(0.25),
            "median": h["pe"].median(), "p75": h["pe"].quantile(0.75), "max": h["pe"].max(),
            "current_percentile": float((h["pe"] <= current).mean()), "eps_ttm": h["eps_ttm"].iloc[-1]}
