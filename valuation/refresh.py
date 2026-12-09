"""`python "DCF Comps Valuation for Costco.py" --refresh-data` -> rebuilds data/cache/.

Everything is pulled point-in-time as of AS_OF_DATE, so re-running it later gives
the same numbers (unless the SEC or Yahoo revise history). The cache is committed,
so the model itself runs offline."""

import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from . import edgar, market
from .config import (AS_OF_DATE, BENCHMARK, CACHE_DIR, COMPOUNDER_TICKERS, PEER_TICKERS, SEC_CIKS,
                     TARGET_CIK, TARGET_TICKER)
from .data import SEC_FUNDAMENTALS


def compare_to_hardcoded(pulled, hard=SEC_FUNDAMENTALS):
    diffs = []
    for k, v in hard.items():
        if k not in pulled:
            continue
        a = pulled[k]
        items = v.items() if isinstance(v, dict) else [(None, v)]
        for kk, vv in items:
            got = a.get(kk) if kk is not None else a
            if got is None or abs(got - vv) > max(0.6 if kk is not None else 0.01, abs(vv) * 1e-3):
                diffs.append((k, kk, vv, got))
    return diffs


def refresh_all(as_of=AS_OF_DATE):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log = {"as_of": as_of, "pulled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    print("[refresh] COST fundamentals from EDGAR...")
    f = edgar.pull_cost_fundamentals(TARGET_CIK, as_of)
    diffs = compare_to_hardcoded(f)
    for d in diffs:
        print(f"  differs from hard-coded: {d}")
    print(f"  {'all fields match' if not diffs else f'{len(diffs)} differences'} vs data.SEC_FUNDAMENTALS")
    (CACHE_DIR / "cost_fundamentals.json").write_text(json.dumps(f, indent=1, sort_keys=True))
    log["fundamentals_diffs_vs_hardcoded"] = len(diffs)

    print("[refresh] peer fundamentals (TTM, point-in-time)...")
    rows = []
    for t in [TARGET_TICKER] + PEER_TICKERS + COMPOUNDER_TICKERS:
        rows.append({"ticker": t, **edgar.peer_fundamentals(SEC_CIKS[t], as_of)})
    pd.DataFrame(rows).to_csv(CACHE_DIR / "peer_fundamentals.csv", index=False)

    print("[refresh] prices (Yahoo)...")
    tickers = [TARGET_TICKER] + PEER_TICKERS + COMPOUNDER_TICKERS + [BENCHMARK]
    start = (date.fromisoformat(as_of) - timedelta(days=int(10.5 * 365))).isoformat()
    end = (date.fromisoformat(as_of) + timedelta(days=1)).isoformat()
    close, adj = market.download_prices(tickers, start, end)
    close.round(4).to_csv(CACHE_DIR / "prices_close.csv")
    adj.round(4).to_csv(CACHE_DIR / "prices_adjclose.csv")
    log["prices_last_date"] = str(close.index.max().date())

    print("[refresh] COST diluted EPS (TTM) history for the P/E band...")
    month_ends = [d.date().isoformat() for d in pd.date_range(start, as_of, freq="ME")] + [as_of]
    eps = edgar.eps_ttm_history(TARGET_CIK, month_ends)
    pd.Series(eps, name="eps_ttm").rename_axis("date").to_csv(CACHE_DIR / "cost_eps_ttm.csv")

    print("[refresh] 10Y Treasury (FRED)...")
    try:
        rf = market.fred_10y(as_of)
        (CACHE_DIR / "risk_free.json").write_text(json.dumps(rf))
        log["risk_free"] = rf
    except Exception as e:
        print(f"  FRED unavailable ({type(e).__name__}) - model keeps the hard-coded rate")

    (CACHE_DIR / "manifest.json").write_text(json.dumps(log, indent=1))
    print(f"[refresh] done -> {CACHE_DIR}")
    return log
