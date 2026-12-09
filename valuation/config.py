"""All model assumptions in one place. Every number has a source or a reason
next to it - if it's a judgement call, it says so."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / "data" / "cache"

TARGET_TICKER = "COST"
TARGET_CIK = 909832
PEER_TICKERS = ["WMT", "TGT", "BJ", "KR"]
# second peer set: high-quality, defensive compounders - arguably closer to how
# the market actually prices Costco than other grocers/big-box retailers are
COMPOUNDER_TICKERS = ["PG", "KO", "PEP", "MCD", "HD"]
SEC_CIKS = {"COST": 909832, "WMT": 104169, "TGT": 27419, "BJ": 1531152, "KR": 56873,
            "PG": 80424, "KO": 21344, "PEP": 77476, "MCD": 63908, "HD": 354950}
BENCHMARK = "^GSPC"

# point-in-time: everything (prices, filings) is as of this date unless --live
AS_OF_DATE = "2026-09-23"
# generic client name for SEC's fair-access policy (they require a UA string)
SEC_USER_AGENT = "equity-valuation-model research@example.com"

FORECAST_YEARS = 5

# --- discount rate -----------------------------------------------------------
TERMINAL_GROWTH_RATE = 0.025   # gordon growth, ~long run GDP/inflation, 2-3% is standard
EQUITY_RISK_PREMIUM = 0.045    # Damodaran implied ERP, mid-2026
AA_CREDIT_SPREAD = 0.005       # COST is S&P AA rated, so a small spread over rf
TAX_RATE = 0.25                # COST's effective rate: 24.4% FY24, 25.1% FY25

# --- membership segment ------------------------------------------------------
RENEWAL_RATE = 0.898           # FY25 10-K, worldwide (92.3% US & Canada)
# v2 grew sign-ups at a fixed 2.7%; v3 ties them to the modelled warehouse count
WAREHOUSE_GROWTH_V2 = 0.027
# Executive share 45.5% (FY23) -> 47.8% (FY25), ~+1.1pp/yr; an upgrade adds ~$65
# on a ~$71 average fee -> fee per member drifts up ~1%/yr from mix alone
EXEC_MIX_UPLIFT = 0.010
# hikes in 2006, 2011, 2017, Sep 2024 (~every 5.5-7yrs, ~8% each). next assumed in
# yr4 (~FY2030), recognised ratably: half in the hike year, half the year after
FEE_HIKE_PCT = 0.08
FEE_HIKE_YEAR = 4
# fees treated as ~100% contribution - Costco doesn't disclose membership costs,
# so this is an attribution choice, not a fact
MEMBERSHIP_FEE_CONTRIBUTION = 1.0

# --- merchandise (warehouse-level build) -------------------------------------
# comparable sales (ex gas & FX): FY23 5%, FY24 6%, FY25 8%, FY26 36wk YTD 7%.
# start at the latest, fade to a long-run comp of ~inflation + 1.5pts traffic/ticket
COMP_START = 0.07
COMP_LONG_RUN = 0.04
# net openings: 23 (FY23), 29 (FY24), 24 (FY25); management talks about ~25-30 a year
NET_OPENINGS_BASE = 27
NET_OPENINGS_GROWTH = 0.03
# a new warehouse sells well below a mature one in year 1. FY25: net sales +8.1%
# vs comps +6% on 2.7% unit growth -> ~0.8; FY26 YTD: +9.6% vs +8% on ~3% -> ~0.5
NEW_WAREHOUSE_PRODUCTIVITY = 0.6
# capex = maintenance (~D&A) + growth capex per net opening. the per-opening figure
# is calibrated from (capex - D&A) / net openings over FY23-25 (it includes depots,
# IT and relocations, so it's an all-in number, not a building cost)
CAPEX_PER_OPENING_INFLATION = 0.03

# --- merchandise margin path -------------------------------------------------
TREND_CAPTURE_BASE = 0.5       # fraction of the historical bps/yr expansion kept

# --- three-stage structure ---------------------------------------------------
# stage 1: 5 explicit years. stage 2: growth fades linearly from the yr5 rate to
# terminal over FADE_YEARS, and the return on new capital fades from the stage-1
# incremental ROIC to TERMINAL_RONIC. stage 3: value-driver terminal value.
FADE_YEARS = 10
STAGE1_ROIIC_CAP = 0.60        # sanity cap on the stage-1 incremental ROIC
# Costco earns ~35-39% on existing operating capital; the perpetuity return on
# *new* capital is set well below that, as competition should erode it
TERMINAL_RONIC = 0.15

# --- conventions / balance sheet ---------------------------------------------
MID_YEAR = True                # cash flows arrive through the year, not on 31 Dec
# operating leases as debt: add the liability to debt and the implied interest
# (liability x lease discount rate) back to EBIT, since GAAP rent sits above EBIT
OP_LEASE_RATE = 0.0305         # FY25 10-K weighted-average operating lease discount rate

# --- beta --------------------------------------------------------------------
BETA_PROVIDER_RANGE = (0.60, 0.90)   # author's survey of published betas

# --- sensitivity / Monte Carlo -------------------------------------------------
WACC_SENSITIVITY_RANGE = np.arange(-0.010, 0.0101, 0.005)
TERMINAL_GROWTH_SENSITIVITY_VALUES = np.array([0.015, 0.020, 0.025, 0.030])
BETA_GRID = np.array([0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
ERP_GRID = np.array([0.040, 0.045, 0.050, 0.055])
MC_DRAWS = 10_000
MC_SEED = 42
