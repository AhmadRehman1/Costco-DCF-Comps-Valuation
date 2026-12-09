"""
Costco (COST) equity valuation - DCF + comparable companies.

v2 builds out the four limitations flagged in v1:
  1. margin path      - merchandise margin is no longer held flat; bear/base/bull
                        capture 0% / 50% / 100% of the historical expansion trend,
                        and a reverse DCF solves for the margin the market implies
  2. FCFF waterfall   - EBIT -> NOPAT -> +D&A -> -capex -> -dNWC from 10-K line
                        items, reconciled against the v1 OCF - capex proxy
  3. segment split    - membership fees (members x fee per member, driven by
                        renewal rate, sign-ups, Executive mix and fee hikes)
                        modelled separately from merchandise sales
  4. beta             - reported, Blume-adjusted, bottom-up (peer) and regression
                        betas side by side, a beta x ERP grid, and the implied beta
                        that reconciles the DCF to the market price

The v1 model (OCF - capex, flat blended FCF margin) is kept as run_dcf_simple()
so the valuation bridge can show what each change is worth.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Config / assumptions
# ---------------------------------------------------------------------------

TARGET_TICKER = "COST"
PEER_TICKERS = ["WMT", "TGT", "BJ", "KR"]
AS_OF_DATE = "2026-09-23"

FORECAST_YEARS = 5

# growth fades from latest growth (yr1) down to 3yr historical CAGR (yr5)
# instead of holding one flat rate - see README for why

TERMINAL_GROWTH_RATE = 0.025   # gordon growth, ~long run GDP/inflation, 2-3% is standard
EQUITY_RISK_PREMIUM = 0.045    # Damodaran implied ERP, mid-2026
AA_CREDIT_SPREAD = 0.005       # COST is S&P AA rated, so a small spread over rf
TAX_RATE = 0.25                # COST's effective rate: 24.4% FY24, 25.1% FY25

WACC_SENSITIVITY_RANGE = np.arange(-0.010, 0.0101, 0.005)
TERMINAL_GROWTH_SENSITIVITY_VALUES = np.array([0.015, 0.020, 0.025, 0.030])
BETA_GRID = np.array([0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
ERP_GRID = np.array([0.040, 0.045, 0.050, 0.055])

# --- membership segment drivers -------------------------------------------
# renewal: FY25 10-K, 89.8% worldwide (92.3% US & Canada)
RENEWAL_RATE = 0.898
# gross new sign-ups grow with warehouse count: 24 net new warehouses in FY25
# on a ~890 base is ~2.7% unit growth
WAREHOUSE_GROWTH = 0.027
# Executive share of paid members went 45.5% (FY23) -> 47.8% (FY25), ~+1.1pp/yr.
# an upgrade adds ~$65 on a ~$71 average fee, so mix shift lifts fee per member ~1%/yr
EXEC_MIX_UPLIFT = 0.010
# fee hikes: 2006, 2011, 2017, Sep 2024 - roughly every 5.5-7 years, ~8% each time
# ($60->$65 Gold Star, $120->$130 Executive in 2024). next one assumed in forecast
# yr4 (~FY2030), recognised ratably so half lands in the hike year, half the year after
FEE_HIKE_PCT = 0.08
FEE_HIKE_YEAR = 4
# membership fees treated as ~100% contribution to operating income. Costco doesn't
# disclose a membership cost line, so this is an attribution choice, not a fact -
# it means "merchandise margin" is everything else
MEMBERSHIP_FEE_CONTRIBUTION = 1.0

# --- merchandise margin path ------------------------------------------------
# fraction of the historical bps/yr expansion trend carried forward
TREND_CAPTURE_BASE = 0.5

# --- terminal value ---------------------------------------------------------
# value-driver TV: NOPAT_{T+1} * (1 - g / RONIC) / (WACC - g).
# Costco's operating ROIC on existing capital is ~35%+ (see history table); the
# return on *new* capital in perpetuity is set well below that, as competition
# should erode it over time
TERMINAL_RONIC = 0.15

# published beta range across providers / lookback windows (author's survey)
BETA_PROVIDER_RANGE = (0.60, 0.90)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

# market snapshot fallback, $ millions unless noted. sources: StockAnalysis.com
# (aggregates SEC filings), FRED, Damodaran. pulled 23 Sep 2026.
FALLBACK_DATA = {
    "risk_free_rate": 0.0496,   # FRED DGS10, 10Y Treasury, 22 Sep 2026
    "COST": {
        "name": "Costco Wholesale Corp",
        "price": 895.09,
        "shares_out": 443.5,          # millions, MRQ
        "market_cap": 396_950,
        "beta": 0.86,                  # 5Y monthly vs S&P 500
        "total_debt": 8_232,           # MRQ balance sheet
        "cash_and_sti": 19_996,
        "trailing_pe": 45.24,
        "forward_pe": 41.19,
        "ev_ebitda": 28.07,
        "price_to_sales": 1.36,
        "enterprise_value": 387_120,
        "ebitda_ttm": 13_790,
        "revenue_history": {2022: 226_954, 2023: 242_290, 2024: 254_453, 2025: 275_235},
        "revenue_ttm": 293_587,
        "revenue_growth_ttm": 0.0923,
        "fcf_history": {2022: 3_501, 2023: 6_745, 2024: 6_629, 2025: 7_837},  # OCF - capex
    },
    "WMT": {"name": "Walmart Inc", "price": 109.86, "market_cap": 871_600, "beta": 0.59,
            "trailing_pe": 39.90, "forward_pe": 36.71, "ev_ebitda": 21.27,
            "price_to_sales": 1.19, "enterprise_value": 933_740, "ebitda_ttm": 44_070},
    "TGT": {"name": "Target Corp", "price": 157.90, "market_cap": 71_730, "beta": 0.99,
            "trailing_pe": 16.49, "forward_pe": 17.12, "ev_ebitda": 10.01,
            "price_to_sales": 0.67, "enterprise_value": 85_630, "ebitda_ttm": 8_590},
    "BJ": {"name": "BJ's Wholesale Club Holdings", "price": 90.97, "market_cap": 11_490, "beta": 0.18,
           "trailing_pe": 19.93, "forward_pe": 18.72, "ev_ebitda": 12.49,
           "price_to_sales": 0.52, "enterprise_value": 14_470, "ebitda_ttm": 1_160},
    "KR": {"name": "The Kroger Co", "price": 58.56, "market_cap": 34_580, "beta": 0.41,
           "trailing_pe": 34.03, "forward_pe": 10.96, "ev_ebitda": 7.10,
           "price_to_sales": 0.23, "enterprise_value": 57_460, "ebitda_ttm": 8_040},
}

# operating fundamentals straight from Costco's 10-K filings (SEC EDGAR XBRL +
# filing text), $ millions, fiscal years end ~31 Aug. FY2023 was a 53-week year.
# these always come from here, not yfinance - yfinance doesn't break out
# membership fees, members or balance-sheet working capital lines.
# only filings public before AS_OF_DATE are used (the FY2026 10-K was filed
# 7 Oct 2026, so it's deliberately excluded to avoid look-ahead).
SEC_FUNDAMENTALS = {
    "net_sales":        {2021: 192_052, 2022: 222_730, 2023: 237_710, 2024: 249_625, 2025: 269_912},
    "membership_fees":  {2021: 3_877, 2022: 4_224, 2023: 4_580, 2024: 4_828, 2025: 5_323},
    "operating_income": {2021: 6_708, 2022: 7_793, 2023: 8_114, 2024: 9_285, 2025: 10_383},
    "d_and_a":          {2021: 1_781, 2022: 1_900, 2023: 2_077, 2024: 2_237, 2025: 2_426},
    "capex":            {2021: 3_588, 2022: 3_891, 2023: 4_323, 2024: 4_710, 2025: 5_498},
    "ocf":              {2021: 8_958, 2022: 7_392, 2023: 11_068, 2024: 11_339, 2025: 13_335},
    "sbc":              {2021: 665, 2022: 724, 2023: 774, 2024: 818, 2025: 860},
    "current_assets":   {2021: 29_505, 2022: 32_696, 2023: 35_879, 2024: 34_246, 2025: 38_380},
    "cash":             {2021: 11_258, 2022: 10_203, 2023: 13_700, 2024: 9_906, 2025: 14_161},
    "short_term_inv":   {2021: 917, 2022: 846, 2023: 1_534, 2024: 1_238, 2025: 1_123},
    "current_liabilities": {2021: 29_441, 2022: 31_998, 2023: 33_583, 2024: 35_464, 2025: 37_108},
    "current_debt":     {2021: 799, 2022: 73, 2023: 1_081, 2024: 103, 2025: 75},
    "ppe_net":          {2021: 23_492, 2022: 24_646, 2023: 26_684, 2024: 29_032, 2025: 31_909},
    "op_lease_rou":     {2021: 2_890, 2022: 2_774, 2023: 2_713, 2024: 2_617, 2025: 2_725},
    "paid_members":     {2021: 61.7, 2022: 65.8, 2023: 71.0, 2024: 76.2, 2025: 81.0},   # millions
    "executive_members": {2023: 32.3, 2024: 35.4, 2025: 38.7},                          # millions
    # one-offs added back to get a normalised operating margin trend
    # (FY23: $391M charge on charter shipping leases)
    "unusual_items":    {2023: 391},
    # Q3 FY2026 10-Q (36 weeks to 10 May 2026, filed 3 Jun 2026) -> TTM = FY25 + YTD26 - YTD25
    "ytd_current": {"net_sales": 203_374, "membership_fees": 4_057, "operating_income": 7_884},
    "ytd_prior":   {"net_sales": 185_480, "membership_fees": 3_599, "operating_income": 7_042},
    # Q3 FY26 alone (12 weeks): fees +10.7% y/y on +4.1% members, so the Sep 2024
    # hike is still flowing through TTM - the run-rate is used for the fee base
    "q_latest": {"membership_fees": 1_373, "weeks": 12},
    "paid_members_latest": 82.9,       # 10 May 2026
    "paid_members_year_ago": 79.6,     # 11 May 2025
}


def fetch_live_data(ticker):
    """Try yfinance for the market snapshot. Returns None on failure/missing data
    so caller can fall back instead of crashing - yfinance's free endpoints get
    rate limited/blocked fairly often."""
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        info = t.info
        if not info or (info.get("regularMarketPrice") is None and info.get("currentPrice") is None):
            return None

        def m(key):
            return info.get(key) / 1e6 if info.get(key) else None

        data = {
            "name": info.get("longName", ticker),
            "price": info.get("currentPrice") or info.get("regularMarketPrice"),
            "shares_out": m("sharesOutstanding"),
            "market_cap": m("marketCap"),
            "beta": info.get("beta"),
            "total_debt": m("totalDebt"),
            "cash_and_sti": m("totalCash"),
            "trailing_pe": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "ev_ebitda": info.get("enterpriseToEbitda"),
            "price_to_sales": info.get("priceToSalesTrailing12Months"),
            "enterprise_value": m("enterpriseValue"),
            "ebitda_ttm": m("ebitda"),
            "revenue_ttm": m("totalRevenue"),
            "revenue_growth_ttm": info.get("revenueGrowth"),
        }
        if not (data["price"] and data["beta"] and data["market_cap"]):
            return None
        # keep the fallback's historical series for the v1 model / anything missing live
        base = FALLBACK_DATA.get(ticker, {})
        return {**base, **{k: v for k, v in data.items() if v is not None}}

    except Exception as e:
        print(f"  [yfinance] {ticker} pull failed ({type(e).__name__}: {e}) - using fallback data.")
        return None


def get_company_data(ticker):
    live = fetch_live_data(ticker)
    if live is not None:
        print(f"  [{ticker}] live yfinance data")
        return live, "yfinance (live)"
    print(f"  [{ticker}] fallback data (as of {AS_OF_DATE})")
    return FALLBACK_DATA[ticker], f"manual fallback, {AS_OF_DATE}"


def get_risk_free_rate():
    """10Y Treasury yield via yfinance ^TNX, else the FRED fallback value."""
    try:
        import yfinance as yf
        tnx = yf.Ticker("^TNX")
        rate = tnx.info.get("regularMarketPrice") or tnx.info.get("previousClose")
        if rate:
            return rate / 100
    except Exception:
        pass
    print(f"  [risk-free rate] fallback: {FALLBACK_DATA['risk_free_rate']:.2%} (FRED, 22 Sep 2026)")
    return FALLBACK_DATA["risk_free_rate"]


def compute_regression_beta(ticker, benchmark="^GSPC", period="5y", interval="1mo"):
    """OLS slope of stock returns on index returns. Needs live prices, so returns
    None (and the beta panel just skips it) when yfinance is unavailable."""
    try:
        import yfinance as yf
        px = yf.download([ticker, benchmark], period=period, interval=interval,
                         auto_adjust=True, progress=False)["Close"].dropna()
        rets = px.pct_change().dropna()
        if len(rets) < 20:
            return None
        slope, _ = np.polyfit(rets[benchmark], rets[ticker], 1)
        return float(slope)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Historical analysis (10-K)
# ---------------------------------------------------------------------------

def build_history(f=SEC_FUNDAMENTALS, tax_rate=TAX_RATE):
    """Turns raw 10-K lines into the ratios the forecast is driven from, plus a
    historical FCFF build to reconcile against the v1 OCF - capex proxy."""
    years = sorted(f["net_sales"])
    h = pd.DataFrame(index=pd.Index(years, name="FY"))
    for k in ["net_sales", "membership_fees", "operating_income", "d_and_a", "capex", "ocf", "sbc",
              "current_assets", "cash", "short_term_inv", "current_liabilities", "current_debt",
              "ppe_net", "op_lease_rou", "paid_members"]:
        h[k] = pd.Series(f[k])
    h["executive_members"] = pd.Series(f["executive_members"])
    h["unusual_items"] = pd.Series(f["unusual_items"]).reindex(years).fillna(0)

    h["revenue"] = h["net_sales"] + h["membership_fees"]
    h["ebit_normalised"] = h["operating_income"] + h["unusual_items"]
    h["ebit_margin_norm"] = h["ebit_normalised"] / h["revenue"]
    # merchandise EBIT = total EBIT less the membership fee contribution
    h["merch_ebit_norm"] = h["ebit_normalised"] - h["membership_fees"] * MEMBERSHIP_FEE_CONTRIBUTION
    h["merch_margin_norm"] = h["merch_ebit_norm"] / h["net_sales"]
    h["fee_share_of_revenue"] = h["membership_fees"] / h["revenue"]
    h["fee_share_of_ebit"] = h["membership_fees"] * MEMBERSHIP_FEE_CONTRIBUTION / h["ebit_normalised"]

    # operating NWC: current assets ex cash/investments, less current liabilities ex debt.
    # Costco's is negative - suppliers are paid after the goods are sold and members
    # prepay fees - so growth *releases* cash rather than consuming it
    h["op_current_assets"] = h["current_assets"] - h["cash"] - h["short_term_inv"]
    h["op_current_liabilities"] = h["current_liabilities"] - h["current_debt"]
    h["nwc"] = h["op_current_assets"] - h["op_current_liabilities"]
    h["nwc_pct"] = h["nwc"] / h["revenue"]
    h["delta_nwc"] = h["nwc"].diff()

    h["da_pct"] = h["d_and_a"] / h["revenue"]
    h["capex_pct"] = h["capex"] / h["revenue"]

    h["nopat"] = h["operating_income"] * (1 - tax_rate)
    h["fcff"] = h["nopat"] + h["d_and_a"] - h["capex"] - h["delta_nwc"]
    h["ocf_minus_capex"] = h["ocf"] - h["capex"]
    h["fcff_vs_ocf_capex_gap"] = h["ocf_minus_capex"] - h["fcff"]

    h["invested_capital"] = h["ppe_net"] + h["op_lease_rou"] + h["nwc"]
    h["roic"] = h["nopat"] / h["invested_capital"].rolling(2).mean()
    h["fee_per_member"] = h["membership_fees"] / h["paid_members"].rolling(2).mean()
    h["exec_share"] = h["executive_members"] / h["paid_members"]
    return h


def derive_drivers(hist, f=SEC_FUNDAMENTALS):
    """Base-year (TTM) levels and historical ratios used by the forecast engine."""
    last = hist.index.max()
    last3 = hist.index[-3:]
    ttm = {k: f["net_sales" if k == "net_sales" else k][last] + f["ytd_current"][k] - f["ytd_prior"][k]
           for k in ["net_sales", "membership_fees", "operating_income"]}
    ttm_revenue = ttm["net_sales"] + ttm["membership_fees"]

    members_now, members_ago = f["paid_members_latest"], f["paid_members_year_ago"]
    # gross sign-ups over the last 12m implied by the renewal rate
    gross_adds = members_now - members_ago * RENEWAL_RATE

    slope = np.polyfit(hist.index.values.astype(float), hist["merch_margin_norm"].values, 1)[0]
    n = last3[-1] - hist.index[-4]

    return {
        "ttm_revenue": ttm_revenue,
        "ttm_net_sales": ttm["net_sales"],
        "ttm_membership_fees": ttm["membership_fees"],
        "ttm_ebit": ttm["operating_income"],
        "ttm_merch_margin": (ttm["operating_income"] - ttm["membership_fees"] * MEMBERSHIP_FEE_CONTRIBUTION)
                            / ttm["net_sales"],
        "net_sales_growth_latest": f["ytd_current"]["net_sales"] / f["ytd_prior"]["net_sales"] - 1,
        "net_sales_cagr_3y": (hist.loc[last, "net_sales"] / hist.loc[hist.index[-4], "net_sales"]) ** (1 / n) - 1,
        "revenue_cagr_3y": (hist.loc[last, "revenue"] / hist.loc[hist.index[-4], "revenue"]) ** (1 / n) - 1,
        "merch_margin_3y_avg": hist.loc[last3, "merch_margin_norm"].mean(),
        "merch_margin_slope": slope,
        "ebit_margin_3y_avg": hist.loc[last3, "ebit_margin_norm"].mean(),
        "da_pct": hist.loc[last3, "da_pct"].mean(),
        "capex_pct": hist.loc[last, "capex_pct"],   # latest yr - capex is stepping up with openings
        "nwc_pct": hist.loc[last3, "nwc_pct"].mean(),
        "members_base": members_now,
        "gross_adds_base": gross_adds,
        # latest-quarter annualised fees / period-end members, so the tail of the
        # Sep 2024 fee hike is in the base rather than understated by TTM
        "fee_per_member_base": f["q_latest"]["membership_fees"] * 52 / f["q_latest"]["weeks"] / members_now,
        "fee_per_member_ttm": ttm["membership_fees"] / ((members_now + members_ago) / 2),
        "roic_latest": hist.loc[last, "roic"],
    }


# ---------------------------------------------------------------------------
# WACC
# ---------------------------------------------------------------------------
# WACC = (E/V) * Ke + (D/V) * Kd * (1 - tax)
# market-value weights, not book - WACC is the cost of raising new capital today

def compute_cost_of_equity(beta, risk_free_rate, erp):
    """CAPM: Ke = Rf + beta * ERP"""
    return risk_free_rate + beta * erp


def compute_cost_of_debt(risk_free_rate, credit_spread, tax_rate):
    """pre-tax Kd = Rf + credit spread, then tax-affected since interest is deductible"""
    pre_tax = risk_free_rate + credit_spread
    return pre_tax * (1 - tax_rate)


def compute_wacc(company_data, risk_free_rate, beta=None, erp=EQUITY_RISK_PREMIUM):
    beta = company_data["beta"] if beta is None else beta
    market_cap = company_data["market_cap"]
    total_debt = company_data.get("total_debt") or 0

    ke = compute_cost_of_equity(beta, risk_free_rate, erp)
    kd_at = compute_cost_of_debt(risk_free_rate, AA_CREDIT_SPREAD, TAX_RATE)

    total_capital = market_cap + total_debt
    w_e = market_cap / total_capital
    w_d = total_debt / total_capital
    wacc = w_e * ke + w_d * kd_at

    return {
        "beta": beta,
        "cost_of_equity": ke,
        "cost_of_debt_pretax": risk_free_rate + AA_CREDIT_SPREAD,
        "cost_of_debt_aftertax": kd_at,
        "weight_equity": w_e,
        "weight_debt": w_d,
        "wacc": wacc,
    }


# ---------------------------------------------------------------------------
# Beta
# ---------------------------------------------------------------------------

def blume_adjust(raw_beta):
    """Blume (1975): betas regress toward 1 over time -> 2/3 raw + 1/3 market"""
    return 0.67 * raw_beta + 0.33


def bottom_up_beta(peers_data, target_data, tax_rate=TAX_RATE):
    """Unlever each peer's beta (Hamada), take the median, relever at COST's D/E.
    net debt (EV - market cap) is used as D for every company, floored at 0, so
    the unlever and relever steps use the same definition. median rather than
    mean because single-name betas are noisy (BJ's 0.18 is clearly an outlier)."""
    rows = []
    for t, d in peers_data.items():
        net_debt = max((d.get("enterprise_value") or d["market_cap"]) - d["market_cap"], 0)
        de = net_debt / d["market_cap"]
        rows.append({"Ticker": t, "levered_beta": d["beta"], "net_debt_to_equity": de,
                     "unlevered_beta": d["beta"] / (1 + (1 - tax_rate) * de)})
    df = pd.DataFrame(rows).set_index("Ticker")
    bu = df["unlevered_beta"].median()
    t_net_debt = max((target_data.get("enterprise_value") or target_data["market_cap"])
                     - target_data["market_cap"], 0)
    t_de = t_net_debt / target_data["market_cap"]
    return bu * (1 + (1 - tax_rate) * t_de), df


# ---------------------------------------------------------------------------
# DCF - v1 (kept for the bridge)
# ---------------------------------------------------------------------------

def historical_revenue_cagr(revenue_history, years=3):
    """(end/start)^(1/n) - 1, smooths out any one noisy year"""
    yrs = sorted(revenue_history.keys())[-(years + 1):]
    start_val, end_val = revenue_history[yrs[0]], revenue_history[yrs[-1]]
    n = yrs[-1] - yrs[0]
    return (end_val / start_val) ** (1 / n) - 1


def historical_fcf_margin(revenue_history, fcf_history, years=3):
    """avg (OCF - capex)/revenue over last N years"""
    common_years = sorted(set(revenue_history) & set(fcf_history))[-years:]
    return float(np.mean([fcf_history[y] / revenue_history[y] for y in common_years]))


def build_growth_path(start_growth, end_growth, n_years):
    return np.linspace(start_growth, end_growth, n_years)


def run_dcf_simple(company_data, wacc, terminal_growth_rate):
    """v1: blended revenue x flat 3yr-avg (OCF - capex) margin, Gordon growth TV."""
    revenue_history = company_data["revenue_history"]
    fcf_history = company_data["fcf_history"]
    revenue_base = company_data.get("revenue_ttm") or revenue_history[max(revenue_history)]
    start_growth = company_data.get("revenue_growth_ttm") or historical_revenue_cagr(revenue_history, 1)
    end_growth = historical_revenue_cagr(revenue_history, min(3, len(revenue_history) - 1))
    growth_path = build_growth_path(start_growth, end_growth, FORECAST_YEARS)
    fcf_margin = historical_fcf_margin(revenue_history, fcf_history, years=3)

    rev, fcfs = revenue_base, []
    for g in growth_path:
        rev *= 1 + g
        fcfs.append(rev * fcf_margin)
    dfs = [1 / (1 + wacc) ** t for t in range(1, FORECAST_YEARS + 1)]
    tv = fcfs[-1] * (1 + terminal_growth_rate) / (wacc - terminal_growth_rate)
    ev = sum(f * d for f, d in zip(fcfs, dfs)) + tv * dfs[-1]
    net_debt = (company_data.get("total_debt") or 0) - (company_data.get("cash_and_sti") or 0)
    price = (ev - net_debt) / company_data["shares_out"]
    return {"implied_share_price": price, "enterprise_value": ev, "fcf_margin": fcf_margin}


# ---------------------------------------------------------------------------
# DCF - v2 (segment FCFF build)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Assumptions:
    label: str = "Base"
    segment_split: bool = True
    margin_mode: str = "trend"               # "flat_3y" | "trend" | "target"
    trend_capture: float = TREND_CAPTURE_BASE
    merch_margin_target_yr5: float = None    # used when margin_mode == "target" (reverse DCF)
    terminal_method: str = "value_driver"    # "value_driver" | "gordon_fcff"
    ronic: float = TERMINAL_RONIC            # None -> RONIC = WACC (growth adds no value)
    renewal_rate: float = RENEWAL_RATE
    warehouse_growth: float = WAREHOUSE_GROWTH
    exec_mix_uplift: float = EXEC_MIX_UPLIFT
    fee_hike_pct: float = FEE_HIKE_PCT
    fee_hike_year: int = FEE_HIKE_YEAR       # None -> no hike in the forecast window


def merch_margin_path(drv, a):
    t = np.arange(1, FORECAST_YEARS + 1)
    if a.margin_mode == "flat_3y":
        return np.full(FORECAST_YEARS, drv["merch_margin_3y_avg"])
    if a.margin_mode == "trend":
        return drv["ttm_merch_margin"] + drv["merch_margin_slope"] * a.trend_capture * t
    if a.margin_mode == "target":
        return np.linspace(drv["ttm_merch_margin"], a.merch_margin_target_yr5, FORECAST_YEARS + 1)[1:]
    raise ValueError(a.margin_mode)


def project_membership(drv, a):
    """members_t = members_{t-1} * renewal + gross sign-ups_t
    fee revenue_t = avg members_t * fee per member_t
    sign-ups grow with the warehouse base; fee per member drifts up with
    Executive mix and steps up when a fee hike is phased in."""
    members_prev, adds, fee = drv["members_base"], drv["gross_adds_base"], drv["fee_per_member_base"]
    hike_factor = 1 + a.fee_hike_pct
    rows = []
    for t in range(1, FORECAST_YEARS + 1):
        adds *= 1 + a.warehouse_growth
        members = members_prev * a.renewal_rate + adds
        fee *= 1 + a.exec_mix_uplift
        if a.fee_hike_year is not None and t in (a.fee_hike_year, a.fee_hike_year + 1):
            fee *= np.sqrt(hike_factor)   # half the hike each year (ratable recognition)
        rows.append({"paid_members_m": members, "fee_per_member": fee,
                     "membership_fees": (members_prev + members) / 2 * fee})
        members_prev = members
    return pd.DataFrame(rows, index=pd.Index(range(1, FORECAST_YEARS + 1), name="Year"))


def run_dcf(drv, company_data, wacc, terminal_growth_rate, a=Assumptions()):
    years = pd.Index(range(1, FORECAST_YEARS + 1), name="Year")
    p = pd.DataFrame(index=years)

    if a.segment_split:
        growth = build_growth_path(drv["net_sales_growth_latest"], drv["net_sales_cagr_3y"], FORECAST_YEARS)
        p["net_sales_growth"] = growth
        p["net_sales"] = drv["ttm_net_sales"] * np.cumprod(1 + growth)
        mem = project_membership(drv, a)
        p = p.join(mem)
        p["revenue"] = p["net_sales"] + p["membership_fees"]
        p["merch_margin"] = merch_margin_path(drv, a)
        p["merch_ebit"] = p["net_sales"] * p["merch_margin"]
        p["membership_ebit"] = p["membership_fees"] * MEMBERSHIP_FEE_CONTRIBUTION
        p["ebit"] = p["merch_ebit"] + p["membership_ebit"]
    else:
        growth = build_growth_path(company_data["revenue_growth_ttm"], drv["revenue_cagr_3y"], FORECAST_YEARS)
        p["revenue"] = drv["ttm_revenue"] * np.cumprod(1 + growth)
        p["ebit"] = p["revenue"] * drv["ebit_margin_3y_avg"]

    p["revenue_growth"] = p["revenue"] / p["revenue"].shift(1, fill_value=drv["ttm_revenue"]) - 1
    p["ebit_margin"] = p["ebit"] / p["revenue"]
    p["taxes"] = p["ebit"] * TAX_RATE
    p["nopat"] = p["ebit"] - p["taxes"]
    p["d_and_a"] = p["revenue"] * drv["da_pct"]
    p["capex"] = p["revenue"] * drv["capex_pct"]
    nwc = p["revenue"] * drv["nwc_pct"]
    p["delta_nwc"] = nwc - nwc.shift(1, fill_value=drv["ttm_revenue"] * drv["nwc_pct"])
    p["fcff"] = p["nopat"] + p["d_and_a"] - p["capex"] - p["delta_nwc"]
    p["discount_factor"] = 1 / (1 + wacc) ** p.index.values
    p["pv_fcff"] = p["fcff"] * p["discount_factor"]

    g = terminal_growth_rate
    nopat_next = p["nopat"].iloc[-1] * (1 + g)
    if a.terminal_method == "gordon_fcff":
        fcff_next = p["fcff"].iloc[-1] * (1 + g)
        tv = fcff_next / (wacc - g)
        reinvestment_rate = 1 - fcff_next / nopat_next
        implied_ronic = g / reinvestment_rate if reinvestment_rate > 0 else np.inf
    else:
        ronic = wacc if a.ronic is None else a.ronic
        reinvestment_rate = g / ronic
        tv = nopat_next * (1 - reinvestment_rate) / (wacc - g)
        implied_ronic = ronic

    pv_tv = tv * p["discount_factor"].iloc[-1]
    ev = p["pv_fcff"].sum() + pv_tv
    net_debt = (company_data.get("total_debt") or 0) - (company_data.get("cash_and_sti") or 0)
    equity = ev - net_debt
    price = equity / company_data["shares_out"]
    ebitda_T = p["ebit"].iloc[-1] + p["d_and_a"].iloc[-1]

    return {
        "assumptions": a, "projection": p, "wacc": wacc, "terminal_growth_rate": g,
        "terminal_value": tv, "pv_terminal_value": pv_tv, "tv_share_of_ev": pv_tv / ev,
        "terminal_reinvestment_rate": reinvestment_rate, "terminal_ronic": implied_ronic,
        "implied_exit_ev_ebitda": tv / ebitda_T,
        "enterprise_value": ev, "net_debt": net_debt, "equity_value": equity,
        "shares_out": company_data["shares_out"], "implied_share_price": price,
        "current_price": company_data["price"], "pct_over_under": price / company_data["price"] - 1,
    }


def print_dcf(r):
    p = r["projection"]
    cols = ["revenue", "ebit", "nopat", "d_and_a", "capex", "delta_nwc", "fcff"]
    if "membership_fees" in p:
        cols = ["net_sales", "membership_fees"] + cols + ["merch_margin", "paid_members_m"]
    show = p[cols].copy()
    for c in show:
        show[c] = show[c].map(lambda v, c=c: f"{v:.2%}" if c == "merch_margin"
                              else f"{v:,.1f}" if c == "paid_members_m" else f"{v:,.0f}")
    print(show.T.to_string())
    print(f"  PV(FCFF yrs 1-5): ${p['pv_fcff'].sum():,.0f}M   PV(TV): ${r['pv_terminal_value']:,.0f}M "
          f"({r['tv_share_of_ev']:.0%} of EV)")
    print(f"  terminal reinvestment rate {r['terminal_reinvestment_rate']:.0%}, RONIC {r['terminal_ronic']:.1%}, "
          f"implied exit EV/EBITDA {r['implied_exit_ev_ebitda']:.1f}x")
    print(f"  EV ${r['enterprise_value']:,.0f}M - net debt ${r['net_debt']:,.0f}M = equity ${r['equity_value']:,.0f}M")
    verdict = "undervalued" if r["pct_over_under"] > 0 else "overvalued"
    print(f"  implied price ${r['implied_share_price']:,.2f} vs ${r['current_price']:,.2f} "
          f"-> {verdict} by {abs(r['pct_over_under']):.1%}")


# ---------------------------------------------------------------------------
# Scenarios, bridge, reverse DCF
# ---------------------------------------------------------------------------

def scenario_set(wacc):
    return {
        "Bear": Assumptions(label="Bear", margin_mode="flat_3y", renewal_rate=0.88,
                            warehouse_growth=0.02, fee_hike_year=None, ronic=None),
        "Base": Assumptions(label="Base"),
        "Bull": Assumptions(label="Bull", margin_mode="trend", trend_capture=1.0, renewal_rate=0.91,
                            warehouse_growth=0.035, fee_hike_pct=0.10, ronic=0.25),
    }


def run_scenarios(drv, company_data, wacc, g):
    rows, results = [], {}
    for name, a in scenario_set(wacc).items():
        r = run_dcf(drv, company_data, wacc, g, a)
        results[name] = r
        p = r["projection"]
        rows.append({
            "Scenario": name,
            "Merch margin yr5": p["merch_margin"].iloc[-1],
            "Renewal rate": a.renewal_rate,
            "Sign-up growth": a.warehouse_growth,
            "Fee hike": f"{a.fee_hike_pct:.0%} in yr{a.fee_hike_year}" if a.fee_hike_year else "none",
            "Terminal RONIC": r["terminal_ronic"],
            "Membership % of EBIT yr5": p["membership_ebit"].iloc[-1] / p["ebit"].iloc[-1],
            "Implied price": r["implied_share_price"],
            "vs market": r["pct_over_under"],
        })
    return pd.DataFrame(rows).set_index("Scenario"), results


def valuation_bridge(drv, company_data, wacc, g):
    """Walks from the v1 number to the v2 base case one change at a time, so each
    modelling decision's effect on value is visible on its own."""
    steps = [
        ("v1: OCF-capex, flat FCF margin", None),
        ("FCFF waterfall (EBIT-based)", Assumptions(segment_split=False, margin_mode="flat_3y",
                                                    terminal_method="gordon_fcff")),
        ("+ segment split", Assumptions(margin_mode="flat_3y", terminal_method="gordon_fcff")),
        ("+ margin trend (50% capture)", Assumptions(terminal_method="gordon_fcff")),
        ("+ value-driver terminal value", Assumptions()),
    ]
    rows = []
    for label, a in steps:
        price = (run_dcf_simple(company_data, wacc, g)["implied_share_price"] if a is None
                 else run_dcf(drv, company_data, wacc, g, a)["implied_share_price"])
        rows.append({"Step": label, "Implied price": price})
    df = pd.DataFrame(rows).set_index("Step")
    df["Change"] = df["Implied price"].diff()
    return df


def solve_bisect(fn, lo, hi, target, tol=1e-6, max_iter=200):
    """root of fn(x) = target on [lo, hi]; fn must be monotonic. None if not bracketed."""
    f_lo, f_hi = fn(lo) - target, fn(hi) - target
    if f_lo * f_hi > 0:
        return None
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        f_mid = fn(mid) - target
        if abs(f_mid) < tol or (hi - lo) < tol:
            return mid
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


def reverse_dcf(drv, company_data, wacc_components, risk_free_rate, g):
    """What does the market price imply, holding everything else at base case?"""
    price = company_data["price"]
    base = Assumptions()

    implied_wacc = solve_bisect(
        lambda w: run_dcf(drv, company_data, w, g, base)["implied_share_price"],
        g + 0.002, 0.20, price)
    implied_beta = None
    if implied_wacc is not None:
        w_e, w_d = wacc_components["weight_equity"], wacc_components["weight_debt"]
        ke = (implied_wacc - w_d * wacc_components["cost_of_debt_aftertax"]) / w_e
        implied_beta = (ke - risk_free_rate) / EQUITY_RISK_PREMIUM

    wacc = wacc_components["wacc"]
    implied_margin = solve_bisect(
        lambda m: run_dcf(drv, company_data, wacc, g,
                          replace(base, margin_mode="target", merch_margin_target_yr5=m))["implied_share_price"],
        0.0, 0.10, price)

    # same question with the terminal RONIC: how much value must growth create forever?
    implied_ronic = solve_bisect(
        lambda r: run_dcf(drv, company_data, wacc, g, replace(base, ronic=r))["implied_share_price"],
        g + 0.001, 5.0, price)

    return {"implied_wacc": implied_wacc, "implied_beta": implied_beta,
            "implied_merch_margin_yr5": implied_margin, "implied_terminal_ronic": implied_ronic}


# ---------------------------------------------------------------------------
# Comps
# ---------------------------------------------------------------------------

def run_comps(target_ticker, target_data, peers_data):
    rows = []
    for ticker, data in [(target_ticker, target_data)] + list(peers_data.items()):
        rows.append({
            "Ticker": ticker, "Company": data.get("name", ticker),
            "Price": data["price"], "P/E": data["trailing_pe"],
            "EV/EBITDA": data["ev_ebitda"], "P/S": data["price_to_sales"],
        })
    df = pd.DataFrame(rows).set_index("Ticker")

    peer_df = df.loc[list(peers_data.keys())]
    medians = peer_df[["P/E", "EV/EBITDA", "P/S"]].median()
    means = peer_df[["P/E", "EV/EBITDA", "P/S"]].mean()

    target_row = df.loc[target_ticker]
    premium_vs_median = {m: target_row[m] / medians[m] - 1 for m in ["P/E", "EV/EBITDA", "P/S"]}

    return {"table": df, "peer_median": medians, "peer_mean": means, "premium_vs_median": premium_vs_median}


# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------

def run_sensitivity(drv, company_data, base_wacc, wacc_range, terminal_growth_values, a=Assumptions()):
    wacc_values = base_wacc + wacc_range
    grid = pd.DataFrame(index=[f"{w:.2%}" for w in wacc_values],
                        columns=[f"{g:.2%}" for g in terminal_growth_values], dtype=float)
    for w in wacc_values:
        for g in terminal_growth_values:
            if w <= g:  # perpetuity formula breaks if wacc <= g
                continue
            grid.loc[f"{w:.2%}", f"{g:.2%}"] = run_dcf(drv, company_data, w, g, a)["implied_share_price"]
    grid.index.name = "WACC"
    grid.columns.name = "Terminal Growth Rate"
    return grid


def run_beta_erp_grid(drv, company_data, risk_free_rate, g):
    grid = pd.DataFrame(index=[f"{b:.2f}" for b in BETA_GRID],
                        columns=[f"{e:.1%}" for e in ERP_GRID], dtype=float)
    for b in BETA_GRID:
        for e in ERP_GRID:
            w = compute_wacc(company_data, risk_free_rate, beta=b, erp=e)["wacc"]
            grid.loc[f"{b:.2f}", f"{e:.1%}"] = run_dcf(drv, company_data, w, g)["implied_share_price"]
    grid.index.name = "Beta"
    grid.columns.name = "Equity risk premium"
    return grid


def run_beta_panel(drv, company_data, peers_data, risk_free_rate, g):
    reported = company_data["beta"]
    bottom_up, peer_table = bottom_up_beta(peers_data, company_data)
    estimates = [
        ("Provider low end", BETA_PROVIDER_RANGE[0]),
        ("Bottom-up (peer median, relevered)", bottom_up),
        ("Reported 5Y monthly", reported),
        ("Blume-adjusted", blume_adjust(reported)),
        ("Provider high end", BETA_PROVIDER_RANGE[1]),
    ]
    for label, kwargs in [("Regression 5Y monthly (live)", dict(period="5y", interval="1mo")),
                          ("Regression 2Y weekly (live)", dict(period="2y", interval="1wk"))]:
        b = compute_regression_beta(TARGET_TICKER, **kwargs)
        if b is not None:
            estimates.append((label, b))

    rows = []
    for label, b in estimates:
        wc = compute_wacc(company_data, risk_free_rate, beta=b)
        r = run_dcf(drv, company_data, wc["wacc"], g)
        rows.append({"Estimate": label, "Beta": b, "Cost of equity": wc["cost_of_equity"],
                     "WACC": wc["wacc"], "Implied price": r["implied_share_price"],
                     "vs market": r["pct_over_under"]})
    return pd.DataFrame(rows).set_index("Estimate").sort_values("Beta"), peer_table


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

RED, BLUE, GREY, GREEN = "#C0392B", "#2E86C1", "#7F8C8D", "#27AE60"


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / name, dpi=150)
    plt.close(fig)


def plot_sensitivity_heatmap(grid, target_ticker, current_price):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(grid.astype(float), annot=True, fmt=".0f", cmap="RdYlGn",
                center=current_price, cbar_kws={"label": "Implied share price ($)"},
                linewidths=0.5, ax=ax)
    ax.set_title(f"{target_ticker} base-case DCF sensitivity vs current price ${current_price:,.2f}")
    ax.set_xlabel("Terminal Growth Rate")
    ax.set_ylabel("WACC")
    _save(fig, "sensitivity_heatmap.png")


def plot_beta_erp_heatmap(grid, target_ticker, current_price):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(grid.astype(float), annot=True, fmt=".0f", cmap="RdYlGn",
                center=current_price, cbar_kws={"label": "Implied share price ($)"},
                linewidths=0.5, ax=ax)
    ax.set_title(f"{target_ticker} implied price: beta x equity risk premium")
    _save(fig, "beta_erp_heatmap.png")


def plot_comps_chart(comps_result, target_ticker):
    df = comps_result["table"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    colors = [RED if t == target_ticker else BLUE for t in df.index]
    for ax, metric in zip(axes, ["P/E", "EV/EBITDA", "P/S"]):
        ax.bar(df.index, df[metric], color=colors)
        ax.axhline(comps_result["peer_median"][metric], color="black", linestyle="--", linewidth=1,
                   label="Peer median")
        ax.set_title(metric)
        ax.legend(fontsize=8)
    fig.suptitle(f"{target_ticker} vs peers (red = {target_ticker})")
    _save(fig, "comps_multiples_chart.png")


def plot_fcf_projection(dcf_result, target_ticker):
    p = dcf_result["projection"]
    years = [f"Yr {y}" for y in p.index]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(years, p["merch_ebit"] * (1 - TAX_RATE), color=BLUE, label="Merchandise NOPAT")
    ax.bar(years, p["membership_ebit"] * (1 - TAX_RATE), bottom=p["merch_ebit"] * (1 - TAX_RATE),
           color=GREEN, label="Membership NOPAT")
    ax.plot(years, p["fcff"], color=RED, marker="o", linewidth=2, label="FCFF")
    ax.set_ylabel("$M")
    ax.set_title(f"{target_ticker}: base-case NOPAT by segment and FCFF")
    ax.legend(loc="upper left")
    _save(fig, "fcf_projection_chart.png")


def plot_segment_history(hist, target_ticker):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = hist.index.astype(str)
    ax.plot(x, hist["fee_share_of_revenue"] * 100, marker="o", color=GREY, label="Membership fees % of revenue")
    ax.plot(x, hist["fee_share_of_ebit"] * 100, marker="o", color=GREEN,
            label="Membership fees % of operating income")
    for xi, v in zip(x, hist["fee_share_of_ebit"] * 100):
        ax.annotate(f"{v:.0f}%", (xi, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    for xi, v in zip(x, hist["fee_share_of_revenue"] * 100):
        ax.annotate(f"{v:.1f}%", (xi, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_ylim(0, 70)
    ax.set_ylabel("%")
    ax.set_xlabel("Fiscal year")
    ax.set_title(f"{target_ticker}: ~2% of revenue, ~half of operating income")
    ax.legend(loc="center right")
    _save(fig, "segment_mix_history.png")


def plot_valuation_bridge(bridge, current_price, target_ticker):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    labels = list(bridge.index) + ["v2 base case"]
    prices = np.append(bridge["Implied price"].values, bridge["Implied price"].iloc[-1])
    bottoms, heights, colors = [], [], []
    for i, p in enumerate(prices):
        if i == 0 or i == len(prices) - 1:
            bottoms.append(0); heights.append(p); colors.append(BLUE)
        else:
            d = p - prices[i - 1]
            bottoms.append(min(p, prices[i - 1])); heights.append(abs(d)); colors.append(GREEN if d >= 0 else RED)
    ax.bar(range(len(labels)), heights, bottom=bottoms, color=colors)
    for i, p in enumerate(prices):
        txt = f"${p:,.0f}" if i in (0, len(prices) - 1) else f"{p - prices[i-1]:+,.0f}"
        ax.text(i, max(p, prices[i - 1] if i else p) + 12, txt, ha="center", fontsize=9)
    ax.axhline(current_price, color="black", linestyle="--", linewidth=1, label=f"Market ${current_price:,.0f}")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace(": ", ":\n").replace(" (", "\n(") for l in labels], fontsize=8)
    ax.set_ylabel("Implied share price ($)")
    ax.set_title(f"{target_ticker}: what each modelling change is worth (v1 -> v2 base case)")
    ax.legend()
    _save(fig, "valuation_bridge.png")


def plot_scenarios(scen_df, v1_price, current_price, target_ticker):
    fig, ax = plt.subplots(figsize=(8, 5))
    names = ["v1"] + list(scen_df.index)
    vals = [v1_price] + list(scen_df["Implied price"])
    ax.bar(names, vals, color=[GREY, RED, BLUE, GREEN])
    for i, v in enumerate(vals):
        ax.text(i, v + 12, f"${v:,.0f}", ha="center")
    ax.axhline(current_price, color="black", linestyle="--", linewidth=1, label=f"Market ${current_price:,.0f}")
    ax.set_ylabel("Implied share price ($)")
    ax.set_title(f"{target_ticker}: scenario values vs market")
    ax.legend()
    _save(fig, "scenario_chart.png")


def plot_beta_panel(beta_df, current_price, implied_beta, target_ticker):
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"{i}\n(beta {b:.2f})" for i, b in zip(beta_df.index, beta_df["Beta"])]
    ax.barh(labels, beta_df["Implied price"], color=BLUE)
    for i, v in enumerate(beta_df["Implied price"]):
        ax.text(v + 8, i, f"${v:,.0f}", va="center", fontsize=9)
    ax.axvline(current_price, color="black", linestyle="--", linewidth=1,
               label=f"Market ${current_price:,.0f}"
                     + (f" (implied beta {implied_beta:.2f})" if implied_beta is not None else ""))
    ax.set_xlabel("Base-case implied share price ($)")
    ax.set_title(f"{target_ticker}: implied value across beta estimates")
    ax.legend(loc="lower right")
    _save(fig, "beta_panel.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def pct(df, cols):
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(lambda v: f"{v:.2%}" if pd.notna(v) else "")
    return out


def main():
    print(f"Equity valuation: {TARGET_TICKER} (as of {AS_OF_DATE})\n")

    print("[1/8] fetching data...")
    target_data, _ = get_company_data(TARGET_TICKER)
    peers_data = {p: get_company_data(p)[0] for p in PEER_TICKERS}
    risk_free_rate = get_risk_free_rate()

    print("\n[2/8] historical analysis (10-K)...")
    hist = build_history()
    drv = derive_drivers(hist)
    print(pct(hist[["revenue", "membership_fees", "fee_share_of_ebit", "merch_margin_norm",
                    "nwc_pct", "capex_pct", "roic"]],
              ["fee_share_of_ebit", "merch_margin_norm", "nwc_pct", "capex_pct", "roic"]).round(0).to_string())
    recon = hist.loc[hist["fcff"].notna(), ["ocf_minus_capex", "fcff", "fcff_vs_ocf_capex_gap", "sbc"]]
    print("\n  FCFF vs v1 proxy (OCF - capex):")
    print(recon.round(0).to_string())
    print(f"\n  TTM to Q3 FY26: revenue ${drv['ttm_revenue']:,.0f}M, membership fees "
          f"${drv['ttm_membership_fees']:,.0f}M, merch margin {drv['ttm_merch_margin']:.2%}")
    print(f"  merch margin trend: {drv['merch_margin_slope'] * 1e4:+.1f} bps/yr (FY21-25, normalised)")
    print(f"  NWC {drv['nwc_pct']:.2%} of revenue, capex {drv['capex_pct']:.2%}, D&A {drv['da_pct']:.2%}")

    print("\n[3/8] WACC...")
    wc = compute_wacc(target_data, risk_free_rate)
    wacc = wc["wacc"]
    print(f"  rf: {risk_free_rate:.2%}  beta: {wc['beta']:.2f}  Ke: {wc['cost_of_equity']:.2%}  "
          f"Kd(at): {wc['cost_of_debt_aftertax']:.2%}")
    print(f"  weights: {wc['weight_equity']:.1%} equity / {wc['weight_debt']:.1%} debt   WACC: {wacc:.2%}")

    g = TERMINAL_GROWTH_RATE
    print("\n[4/8] DCF - base case (segment FCFF build)...")
    base = run_dcf(drv, target_data, wacc, g)
    print_dcf(base)
    v1_price = run_dcf_simple(target_data, wacc, g)["implied_share_price"]

    print("\n[5/8] valuation bridge + scenarios...")
    bridge = valuation_bridge(drv, target_data, wacc, g)
    print(bridge.round(2).to_string())
    scen_df, _ = run_scenarios(drv, target_data, wacc, g)
    print(pct(scen_df, ["Merch margin yr5", "Renewal rate", "Sign-up growth", "Terminal RONIC",
                        "Membership % of EBIT yr5", "vs market"]).round(2).to_string())

    print("\n[6/8] beta...")
    beta_df, peer_beta_table = run_beta_panel(drv, target_data, peers_data, risk_free_rate, g)
    print(peer_beta_table.round(3).to_string())
    print(pct(beta_df, ["Cost of equity", "WACC", "vs market"]).round(2).to_string())
    beta_erp = run_beta_erp_grid(drv, target_data, risk_free_rate, g)
    print(beta_erp.round(0).to_string())

    print("\n[7/8] reverse DCF (what the market price implies, all else base case)...")
    rev = reverse_dcf(drv, target_data, wc, risk_free_rate, g)
    fmt = lambda v, f: f.format(v + 0.0) if v is not None else "not reachable in search range"
    print(f"  implied WACC: {fmt(rev['implied_wacc'], '{:.2%}')}  -> implied beta {fmt(rev['implied_beta'], '{:.2f}')}")
    print(f"  implied yr5 merchandise margin: {fmt(rev['implied_merch_margin_yr5'], '{:.2%}')} "
          f"(TTM {drv['ttm_merch_margin']:.2%}, base yr5 {base['projection']['merch_margin'].iloc[-1]:.2%})")
    if rev["implied_terminal_ronic"] is None:
        no_reinv = run_dcf(drv, target_data, wacc, g, Assumptions(ronic=1e9))["implied_share_price"]
        print(f"  implied terminal RONIC: none - even zero terminal reinvestment (RONIC -> inf) "
              f"only gets to ${no_reinv:,.0f}")
    else:
        print(f"  implied terminal RONIC: {rev['implied_terminal_ronic']:.0%} (base {TERMINAL_RONIC:.0%})")

    print("\n[8/8] comps, sensitivity, charts...")
    comps_result = run_comps(TARGET_TICKER, target_data, peers_data)
    print(comps_result["table"].to_string())
    for m, prem in comps_result["premium_vs_median"].items():
        print(f"  {TARGET_TICKER}: {abs(prem):.0%} {'premium' if prem > 0 else 'discount'} to peer median on {m}")
    sensitivity_grid = run_sensitivity(drv, target_data, wacc, WACC_SENSITIVITY_RANGE,
                                       TERMINAL_GROWTH_SENSITIVITY_VALUES)
    print(sensitivity_grid.round(0).to_string())

    price = target_data["price"]
    plot_sensitivity_heatmap(sensitivity_grid, TARGET_TICKER, price)
    plot_beta_erp_heatmap(beta_erp, TARGET_TICKER, price)
    plot_comps_chart(comps_result, TARGET_TICKER)
    plot_fcf_projection(base, TARGET_TICKER)
    plot_segment_history(hist, TARGET_TICKER)
    plot_valuation_bridge(bridge, price, TARGET_TICKER)
    plot_scenarios(scen_df, v1_price, price, TARGET_TICKER)
    plot_beta_panel(beta_df, price, rev["implied_beta"], TARGET_TICKER)

    sensitivity_grid.to_csv(RESULTS_DIR / "sensitivity_table.csv")
    beta_erp.to_csv(RESULTS_DIR / "beta_erp_table.csv")
    comps_result["table"].to_csv(RESULTS_DIR / "comps_table.csv")
    base["projection"].to_csv(RESULTS_DIR / "dcf_projection_base.csv")
    hist.to_csv(RESULTS_DIR / "historical_analysis.csv")
    bridge.to_csv(RESULTS_DIR / "valuation_bridge.csv")
    scen_df.to_csv(RESULTS_DIR / "scenarios.csv")
    beta_df.to_csv(RESULTS_DIR / "beta_panel.csv")
    pd.Series(rev).to_csv(RESULTS_DIR / "reverse_dcf.csv", header=["value"])

    print("\ndone - charts/CSVs in ./results/")
    return {"target_data": target_data, "wacc_components": wc, "history": hist, "drivers": drv,
            "dcf_result": base, "bridge": bridge, "scenarios": scen_df, "beta_panel": beta_df,
            "reverse_dcf": rev, "comps_result": comps_result, "sensitivity_grid": sensitivity_grid}


if __name__ == "__main__":
    main()
