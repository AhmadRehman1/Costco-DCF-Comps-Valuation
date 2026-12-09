"""
Costco (COST) equity valuation - DCF + comparable companies.

Entry point. The model lives in the `valuation/` package:
    config.py      every assumption, with its source or reasoning
    data.py        hard-coded fallback data + cache loaders
    edgar.py       point-in-time SEC EDGAR pulls (XBRL + filing text)
    market.py      Yahoo prices, FRED 10Y, regression betas
    refresh.py     --refresh-data: rebuilds data/cache/
    history.py     10-K ratios, NWC, ROIC, warehouse economics
    wacc.py        CAPM / WACC / beta adjustments
    dcf.py         three-stage segment DCF engine (+ the v1 model, kept for the bridge)
    analysis.py    scenarios, bridge, reverse DCF, sensitivity grids, beta panel
    montecarlo.py  Monte Carlo over the judgement-call inputs
    comps.py       peer multiples, point-in-time quality peers, P/E history
    charts.py      everything in results/

Usage:
    python "DCF Comps Valuation for Costco.py"                  # point-in-time, offline from cache
    python "DCF Comps Valuation for Costco.py" --refresh-data   # re-pull SEC / Yahoo / FRED
    python "DCF Comps Valuation for Costco.py" --live           # today's market data
    python "DCF Comps Valuation for Costco.py" --no-cache       # hard-coded data only
"""

from valuation.main import main

if __name__ == "__main__":
    main()
