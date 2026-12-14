# Costco Equity Valuation Model

A DCF and comparable companies analysis of Costco Wholesale Corporation (NASDAQ: COST), built in Python, with automated point-in-time data from SEC EDGAR, Yahoo Finance and FRED.

**Result:** overvalued. The base-case DCF gives $409 a share against a $905 market price (-55%), and none of 10,000 Monte Carlo runs reaches the market price. To justify $905, Costco would need about 8% growth for another 40 years.

I picked Costco because it's expensive by every measure I could throw at it. Both the DCF and the comps analysis independently point the same way, which I found more interesting than a stock where the two methods disagree - it turns the question from "which method is right" into "why is the market paying this much, and is it justified." That question is really the point of the whole project, and v3 is built around answering it directly.

## Headline (as of 23 Sep 2026, close $904.70)

| | Implied price | vs market |
|---|---|---|
| v1 (OCF - capex, flat blended margin) | $404 | -55% |
| v2 (segment FCFF build, two-stage) | $356 | -61% |
| **v3 base case** (three-stage, warehouse build) | **$409** | **-55%** |
| v3 bear / bull | $298 / $509 | -67% / -44% |
| Monte Carlo P10 / P50 / P90 (10,000 draws) | $381 / $459 / $560 | P(value ≥ market) = 0.0% |
| v3 base at the bottom-up beta (0.39) | $606 | -33% |

To justify $905, the reverse DCF needs **8% growth held for another ~40 years after year 5**, which means ~55 years of above-terminal growth in total. That holds the stage-1 incremental ROIC of 40% throughout. The other route is a **5.3% WACC, which implies a beta of ~0.08**. Holding the year-5 growth rate of 5.8% forever still never gets there: the value converges to about $707.

![Football field](results/football_field.png)

The only method that brackets the market price is **Costco's own P/E history**: 10-year interquartile range 32.8-47.4x, against 45.5x today (71st percentile). So the market isn't paying an unusual multiple *for Costco*. It's paying a multiple that no cash-flow model and no peer group supports.

## How to run

```
pip install -r requirements.txt
python "DCF Comps Valuation for Costco.py"                  # point-in-time, runs offline from data/cache
python "DCF Comps Valuation for Costco.py" --refresh-data   # re-pull SEC EDGAR / Yahoo / FRED into data/cache
python "DCF Comps Valuation for Costco.py" --live           # today's market data instead of the as-of snapshot
python "DCF Comps Valuation for Costco.py" --no-cache       # hard-coded fallback data only
python -m pytest -q                                          # 38 tests
```

GitHub Actions runs the tests and an end-to-end model run on every push.

### Data: automated and point-in-time

- **SEC EDGAR** (`valuation/edgar.py`) pulls Costco's fundamentals from the XBRL API and the filing documents themselves. XBRL doesn't break out membership fees, paid members, warehouse count or the 10-Q year-to-date columns, so those are parsed from the filing text.
  - Every XBRL fact carries its filing date, so the pull only uses what was **public before 23 Sep 2026**. The FY2026 10-K (filed 7 Oct 2026) and any later restatements are excluded.
  - Trailing-twelve-month figures are built as FY + YTD − prior-year YTD.
- **Yahoo** supplies daily prices to the as-of date (COST, peers, compounders, S&P 500). They feed the regression betas, the as-of share price and the P/E history.
- **FRED** gives the 10-year Treasury: the last print before the as-of date, 4.96% on 22 Sep.
- **Fallback.** The same filing numbers are still hard-coded in `valuation/data.py`, so the model runs with no network. A test checks that the automated pull matches them field for field, and it currently matches all of them.

### Code layout

`DCF Comps Valuation for Costco.py` is the entry point; the model lives in `valuation/`: `config.py` (every assumption with its source), `edgar.py` / `market.py` / `refresh.py` (data), `history.py` (10-K ratios), `wacc.py`, `dcf.py` (engine), `analysis.py` (scenarios, bridge, reverse DCF, grids), `montecarlo.py`, `comps.py`, `charts.py`.

## How the model got here

![Valuation bridge](results/valuation_bridge.png)

Every modelling decision is a flag on one `Assumptions` object, so the bridge switches them on one at a time and shows what each is worth.

### v2: fixing the v1 limitations

| Change | Value | Why |
|---|---|---|
| FCFF from EBIT instead of OCF − capex | **−$113** | OCF adds back stock-based pay (~$0.86B/yr) and includes interest income the equity bridge already counts. v1 was double-counting. |
| Membership and merchandise split | −$5 | Fees are **~2% of revenue but ~51% of operating income**. Small effect on value, but it creates the renewal, sign-up and fee-hike levers. |
| Merchandise margin trend (50% capture) | +$35 | Margin has risen ~10bps a year (1.47% → 1.89%). v1 held it flat. |
| Value-driver terminal value | +$34 | Growing year-5 FCF at 2.5% kept reinvestment sized for ~6% growth, which implied returns on new capital below WACC. |

### v3: seven further upgrades

1. **Warehouse-level revenue build (+$1).** Net sales growth is now comparable sales plus new warehouses × first-year productivity. Comps fade from 7% to 4%; there are 27 net openings a year (FY23-25: 23 / 29 / 24) at ~60% of a mature warehouse's sales in year one. Capex = maintenance (≈ D&A) + ~$104M all-in per net opening, calibrated from FY23-25. New member sign-ups grow with the warehouse count. The value barely moves, which is reassuring: the top-down and bottom-up builds agree. Capex and sign-ups are now *tied to* growth instead of being a flat share of revenue.
2. **Three-stage DCF (+$38).** After the 5 explicit years, growth fades from the year-5 rate (5.8%) to 2.5% over 10 years. Over the same period the return on new capital fades from stage 1's incremental ROIC (40%, computed from the forecast itself) to 15%. Stage 2 cash flows use the value-driver form, FCFF = NOPAT × (1 − g/RONIC), so reinvestment always matches the growth it buys.
3. **Mid-year discounting (+$16).** Cash arrives through the year, not on its last day.
4. **Balance sheet clean-up (−$1).**
   - Debt now comes from the filings: $5,684M notes plus $1,479M finance leases.
   - $2,668M of operating leases are treated as debt, with the implied interest (3.05% discount rate) added back to EBIT so both sides are consistent.
   - 2.035M unvested RSUs are added to the share count. Future grants are already a cost in EBIT, so counting them again would double-count.
5. **Reverse DCF on duration**, i.e. the implied competitive-advantage period. See below.
6. **Monte Carlo** across the ten judgement-call inputs. See below.
7. **Better comps**: implied prices from peer multiples, a point-in-time quality peer set, a P/E-vs-growth regression, and Costco's own 10-year P/E band.

## What the price implies

![Implied duration](results/implied_duration_curve.png)

| Growth held after year 5 (at 40% ROIIC, then a 10-year fade) | Extra years needed | Total years above terminal growth |
|---|---|---|
| 5.8% (the year-5 rate) | never: converges to ~$707 | - |
| 7% | ~78 | ~93 |
| 8% | ~40 | ~55 |
| 9% | ~28 | ~43 |

Other single-variable solves, with everything else at base:
- **Discount rate:** a 5.28% WACC, i.e. an implied beta of 0.08.
- **Margin:** a year-5 merchandise margin of 7.6%, against 1.9% today.
- **Return on new capital:** no level of terminal RONIC gets there. Even infinite RONIC (zero reinvestment) only reaches $465.

This is the clearest answer I've found to "why is the market paying this much". The price only works if Costco compounds at high single digits **for roughly half a century** while earning ~40% on every new dollar it invests. That has very little precedent for a company already doing ~$300B in revenue.

## Monte Carlo

![Monte Carlo](results/monte_carlo_distribution.png) ![Drivers](results/monte_carlo_drivers.png)

Each of the 10,000 draws samples these inputs uniformly:

- **Discount rate:** beta (0.39-0.91, bottom-up to Blume-adjusted), equity risk premium (4.0-5.5%).
- **Terminal:** terminal growth (1.5-3.0%), terminal RONIC (10-25%), fade length (5-15 years).
- **Operations:** merchandise margin trend capture (0-100%), long-run comps (3-5%), net openings (22-32 a year), renewal rate (88-91%), next fee hike (4-10%).

The results: median $459, P10-P90 $381-560, maximum $738. **Not one draw reaches the market price.**

The rank correlations show the value is mostly a discount-rate question. Beta alone is −0.83, and the equity risk premium −0.31. Every operating assumption is ≤0.23: margin trend, terminal growth, fade length, comps, renewal rate and fee hikes. Uniform ranges are a deliberate choice: there's no data to justify a fancier distribution, and uniform draws make it obvious that the ranges are the assumption.

## Beta

![Beta panel](results/beta_panel.png)

| Estimate | Beta | WACC | Implied price |
|---|---|---|---|
| Regression, 2Y weekly (as of) | 0.35 | 6.49% | $632 |
| Bottom-up (peer 5Y betas unlevered, median, relevered) | 0.39 | 6.66% | $606 |
| Low end of published betas | 0.60 | 7.57% | $499 |
| Reported, 5Y monthly | 0.86 | 8.72% | $409 |
| Regression, 5Y monthly (as of) | 0.88 | 8.80% | $403 |
| High end of published betas | 0.90 | 8.89% | $398 |
| Blume-adjusted | 0.91 | 8.92% | $396 |

My own 5Y monthly regression (0.88) validates the published 0.86. Changing only the window to 2Y weekly gives 0.35. That's CAPM's weak point in a single number: the estimate depends on choices with no right answer. Even the most favourable beta in the table leaves the value about a third below the market. `beta_erp_heatmap.png` crosses beta with the equity risk premium.

## Comps

- **Retail peers** (WMT, TGT, BJ, KR, snapshot multiples): COST trades at a 69% / 152% / 131% premium on P/E, EV/EBITDA and P/S. The peer interquartile range implies $295-706 depending on the multiple.
- **Quality compounders** (PG, KO, PEP, MCD, HD, point-in-time SEC + Yahoo): median P/E 20.8x, against 45.4x for COST. Their margins are far higher than Costco's (12-46% vs 3.8%), so this set mainly shows the market pays Costco *more* than it pays the classic quality names.
- **Does growth explain it?** I regressed P/E on revenue growth across all nine peers. The R² is ~0, and the fitted COST P/E is 24x against 45x actual. Growth doesn't explain the premium.
- **Own history:** the current 45.5x sits at the 71st percentile of the last decade. Costco re-rated from ~30x (2016-19) to 45-60x (2024-25). Applying its own 10-year interquartile range to today's EPS gives $651-942. This is the only method that reaches the market price.

![P/E history](results/pe_history.png)

## Investment verdict

**Overvalued.** v3 gives Costco every structural benefit the earlier versions lacked: 15 years of above-terminal growth, 40% incremental returns that fade only slowly, mid-year cash flows and the warehouse build. The base case still sits 55% below the market, and the whole Monte Carlo distribution sits below it.

In short, the market isn't wrong about Costco being an exceptional business, and the model agrees on that. Its ROIC is 35-39%, and membership fees make up half of operating income with ~90% renewal. Where they disagree is **duration**. The price needs about 40 more years of 8% growth at ~40% returns, or a discount rate close to the risk-free rate. The only thing that supports $905 is Costco's own recent multiple. That is circular: it says the stock is priced like it has been since 2024, not that the price is justified by cash flows. Revenue growth was mid-to-high single digits both before and after the re-rating from ~30x to ~45x.

The main risk to the call is that the market is right about duration and my 10-year fade is too short. The bull case (15-year fade, 25% RONIC) and the duration table show how far that would have to go.

## Remaining limitations

- **Membership contribution.** Treating fees as ~100% margin is still an attribution choice; Costco doesn't disclose membership costs.
- **Calibrations.** Warehouse productivity (60%) and capex per opening ($104M) are calibrated from three years of company-level data, not disclosed unit economics.
- **Stage-2 margins.** Merchandise margins are held at the year-5 level. Only growth and RONIC fade.
- **Monte Carlo independence.** The inputs are drawn independently. In reality, a low beta and long duration probably go together, since that's the market's whole thesis.
- **Regression sample.** The P/E regression has nine points. It's a sanity check, not a pricing model.
- **Snapshot inputs.** Retail-peer multiples and the reported beta still come from the 23 Sep snapshot. The point-in-time table rebuilds P/E and P/S from filings, but EV/EBITDA would need per-company debt tag mapping.

## Outputs (`results/`)

- **Summary:** `summary.json` (every headline number) and `football_field.png` / `.csv`.
- **Bridge and scenarios:** `valuation_bridge.png` / `.csv` (v1 → v2 → v3) and `scenario_chart.png` / `scenarios.csv`.
- **Projections:** `three_stage_fcff.png`, `dcf_three_stage_cashflows.csv`, `fcf_projection_chart.png` and `dcf_projection_base.csv`.
- **Reverse DCF:** `implied_duration_curve.png` / `.csv`, `implied_competitive_advantage.csv` and `reverse_dcf.csv`.
- **Monte Carlo:** `monte_carlo_distribution.png`, `monte_carlo_drivers.png` / `.csv` and `monte_carlo_summary.csv`.
- **Beta:** `beta_panel.png` / `.csv` and `beta_erp_heatmap.png` / `beta_erp_table.csv`.
- **Sensitivity grids:** `sensitivity_heatmap.png` / `sensitivity_table.csv` (WACC × g) and `fade_ronic_heatmap.png` / `fade_ronic_table.csv`.
- **Comps:**
  - Retail peers: `comps_table.csv`, `comps_multiples_chart.png` and `comps_implied_prices.csv`.
  - Point-in-time and regression: `comps_point_in_time.csv`, `pe_vs_growth.png` and `comps_pe_growth_regression.csv`.
  - P/E history: `pe_history.png` / `.csv`.
- **History:** `segment_mix_history.png` and `historical_analysis.csv` (10-K ratios, NWC, ROIC, warehouse economics, FCFF reconciliation).
