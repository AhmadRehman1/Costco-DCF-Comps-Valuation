# Costco Equity Valuation Model

A DCF and comparable companies analysis of Costco Wholesale Corporation (NASDAQ: COST), built in Python. This is a personal project I put together for finance internship applications, following the same structure as my KO/PEP pairs trading backtest.

I picked Costco because it's expensive by every measure I could throw at it. Both the DCF and the comps analysis independently point the same way, which I found more interesting than a stock where the two methods disagree - it turns the question from "which method is right" into "why is the market paying this much, and is it justified." That question is really the point of the whole project, and I get into it properly in the investment verdict section below.

## Headline (as of 23 Sep 2026, price $895.09)

| | Implied price | vs market |
|---|---|---|
| v1 model (OCF - capex, flat blended margin) | $404 | -55% |
| **v2 base case** (segment FCFF build) | **$356** | **-60%** |
| v2 bear / bull | $275 / $409 | -69% / -54% |
| v2 base at bottom-up beta (0.42) | $514 | -43% |

Comps: COST trades at a 68% / 150% / 129% premium to the peer median (WMT, TGT, BJ, KR) on P/E, EV/EBITDA and P/S.

## How to run

```
pip install -r requirements.txt
python "DCF Comps Valuation for Costco.py"
```

yfinance is optional. If it fails (it is rate limited a lot), the market snapshot falls back to hard-coded data from 23 Sep 2026. The operating fundamentals (segment revenue, members, balance sheet) always come from Costco's 10-K / 10-Q filings, hard-coded in `SEC_FUNDAMENTALS` with the source for each. Only filings that were public before the as-of date are used: the FY2026 10-K came out on 7 Oct 2026, so it is left out to avoid look-ahead. Charts and CSVs go to `results/`.

## What changed in v2

The first version had four limitations I flagged myself. v2 builds each one out.

### 1. Margin path (was: FCF margin held flat)

Merchandise operating margin has gone 1.47% → 1.60% → 1.65% → 1.79% → 1.87% from FY21 to FY25 (FY23 normalised for a $391M charter-shipping charge). That's about **+10bps a year**, and the TTM figure is 1.89%. Instead of one flat margin there are now three paths:

- **Bear:** mean-reverts to the 3-year average (1.77%) and stays there. This is the v1 philosophy.
- **Base:** starts at TTM and keeps **half** the historical trend, reaching 2.14% by year 5.
- **Bull:** the full trend continues, reaching 2.38% by year 5.

The **reverse DCF** then asks the opposite question: holding everything else at base case, what year-5 merchandise margin justifies $895? The answer is **~8.9%**, roughly 4.7x today's level and well above anything a warehouse club earns.

### 2. FCFF waterfall (was: OCF - capex as a proxy)

Free cash flow to the firm is now built line by line from 10-K items:

`EBIT → − tax (25%) → NOPAT → + D&A → − capex → − ΔNWC → FCFF`

- **Working capital** is operating current assets (excluding cash and investments) minus operating current liabilities (excluding debt). Costco's is **negative**, at about −4.9% of revenue: it sells inventory before it pays suppliers, and members prepay their fees. So growth *releases* about $1.4B of cash a year in the forecast, rather than consuming it.
- **Capex** is held at the latest-year 2.0% of revenue, up from 1.7-1.8%, because warehouse openings are accelerating. D&A is the 3-year average of 0.87%.
- **Reconciliation:** historical FCFF runs **$0.7-1.7B a year below** OCF - capex. Most of the gap is stock-based compensation (~$0.86B in FY25), which OCF adds back as non-cash but which is a real cost to shareholders. The rest is mainly after-tax interest income on Costco's cash pile, which the equity bridge already credits through net cash. So v1 was double-counting value, and switching to FCFF alone takes **$113 off** the share price.

The terminal value was also fixed. v1 grew year-5 FCF at 2.5% forever. But year-5 FCF still carries the reinvestment needed for ~6-7% growth, so that approach implied a return on new capital *below* WACC. v2 uses the value-driver formula, TV = NOPAT × (1 − g/RONIC) / (WACC − g), with RONIC at 15%. Costco earns ~35-39% on its existing operating capital, so 15% assumes competition erodes returns on new investment.

### 3. Segment split (was: one blended growth and margin assumption)

Membership fees are **1.9% of revenue but 51% of operating income** (FY25; see `segment_mix_history.png`). That's assuming fees carry ~100% contribution, which is an attribution choice because Costco doesn't disclose membership costs. The two segments are now modelled separately:

- **Membership:** `members_t = members_{t-1} × renewal rate + new sign-ups`
  - Renewal rate is 89.8% worldwide (FY25 10-K).
  - New sign-ups grow with the warehouse count: ~2.7% a year, from 24 net new warehouses in FY25.
  - `fee per member` drifts up ~1% a year as the Executive share of members rises (45.5% → 47.8% from FY23 to FY25).
  - The base case adds an 8% fee increase in year 4 (hikes came in 2006, 2011, 2017 and 2024). It is phased in over two years because fees are recognised ratably.
  - The fee base starts from the Q3 FY26 quarterly run-rate, because fees grew 10.7% year on year against 4.1% member growth, so the 2024 increase was still flowing through TTM.
- **Merchandise:** net sales growth fades from the latest 9.6% to the 3-year CAGR of 6.6%, multiplied by the margin path above.

Splitting the segments barely moves the value on its own (−$5). Membership grows a bit more slowly than total revenue had been, and the fee hike offsets most of that. The split matters more for *what it lets you test*: renewal rate, sign-ups and fee increases now each have their own lever, and they drive the bear/bull scenarios.

### 4. Beta (was: one 0.86 point estimate)

Same base-case cash flows, different betas:

| Beta estimate | Beta | WACC | Implied price |
|---|---|---|---|
| Bottom-up (peers unlevered, median, relevered at COST's D/E) | 0.42 | 6.78% | $514 |
| Low end of published betas | 0.60 | 7.59% | $434 |
| Reported 5Y monthly | 0.86 | 8.73% | $356 |
| High end of published betas | 0.90 | 8.91% | $347 |
| Blume-adjusted (0.67 × raw + 0.33) | 0.91 | 8.94% | $345 |

When yfinance is available, the panel also adds live 5Y-monthly and 2Y-weekly regression betas. `beta_erp_heatmap.png` crosses beta (0.4-1.0) with the equity risk premium (4.0-5.5%), since CAPM only ever uses their product. The range of outcomes is $286-549.

Beta is the single biggest judgement call in the model. It moves value by more than the margin and segment assumptions combined. Even so, the reverse DCF shows the market price requires a **WACC of ~4.9%, i.e. an implied beta of ~0**, which is a cost of equity equal to the 10-year Treasury yield. That is the clearest way I found to show CAPM's weak point here: no reasonable beta gets you to $895.

## Investment verdict

v1 ended with a caveat: a gap this large might mean the *model* was missing something, specifically membership economics and operating leverage. v2 models both explicitly, and the gap **widens** slightly, from -55% to -60%. Even stacking every favourable assumption at once doesn't close it: bull-case margins, 91% renewal, 25% RONIC and the bottom-up beta.

So the honest reading is not "the model was missing membership economics." It's that the market is valuing Costco as something closer to a **long-duration, bond-like compounder**. It assumes either a much lower discount rate than CAPM gives, or high growth that lasts far longer than a 5-year forecast with a 2.5% terminal rate can represent. The reverse DCF puts numbers on each:

- ~4.9% WACC (beta ≈ 0), or
- ~8.9% merchandise margin by year 5 (vs 1.9% today), or
- no terminal RONIC is enough: even zero terminal reinvestment only gets to ~$408.

None of these looks plausible on its own. That's why I still land on **overvalued**, with the main risk being duration: if Costco can keep compounding at high single digits for 15-20 years rather than 5, a two-stage DCF structurally understates it.

## Remaining limitations

- **Forecast horizon.** Five explicit years and then 2.5% forever is the binding constraint. The next iteration would add a three-stage model, with a 10-15 year fade from current growth to terminal growth.
- **Membership contribution.** Treating fees as ~100% margin is an attribution choice. A lower contribution would push more operating income onto merchandise and flatter the merchandise margin trend.
- **End-of-year discounting.** Mid-year discounting would add roughly 4% to EV. I kept end-of-year so the result stays comparable to v1.
- **Leases.** Operating leases are not treated as debt. That's consistent, because EBIT is already stated after rent, but it's worth knowing.
- **Bottom-up beta.** It rests on only four peers, one of which (BJ, 0.18) is clearly noisy. The median limits the damage but doesn't remove it. The 0.60-0.90 "published range" is from my own survey of data providers, not something the code pulls.
- **Market data.** The market data is a snapshot. The fundamentals are hard-coded from the filings, so they need updating by hand each quarter.

## Outputs (`results/`)

- `valuation_bridge.png` / `.csv` - v1 → v2 one change at a time
- `scenario_chart.png`, `scenarios.csv` - bear / base / bull
- `beta_panel.png` / `.csv`, `beta_erp_heatmap.png`, `beta_erp_table.csv`
- `segment_mix_history.png`, `historical_analysis.csv` - 10-K ratios, NWC, ROIC, FCFF reconciliation
- `fcf_projection_chart.png`, `dcf_projection_base.csv` - full base-case waterfall
- `sensitivity_heatmap.png` / `sensitivity_table.csv` - WACC × terminal growth
- `reverse_dcf.csv`, `comps_table.csv`, `comps_multiples_chart.png`
