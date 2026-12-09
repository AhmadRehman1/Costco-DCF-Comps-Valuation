"""Hard-coded fallback data plus loaders for the cached automated pulls.

Order of preference for COST's operating fundamentals:
  1. data/cache/cost_fundamentals.json - written by `--refresh-data`, which pulls
     the numbers from SEC EDGAR (XBRL + filing text) point-in-time as of AS_OF_DATE
  2. SEC_FUNDAMENTALS below - the same numbers typed in from the filings, kept so
     the model runs with no network and no cache. tests/test_data.py checks 1 == 2.
"""

import copy
import json

import pandas as pd

from .config import CACHE_DIR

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
        "total_debt": 8_232,           # snapshot figure; v3 uses filing-based debt instead
        "cash_and_sti": 19_996,        # = 18,946 cash + 1,050 ST investments, 10 May 2026 10-Q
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

# Costco 10-K / 10-Q figures, $ millions, fiscal years end ~31 Aug. FY2023 was 53 weeks.
# only filings public before AS_OF_DATE (the FY2026 10-K was filed 7 Oct 2026 - excluded).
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
    "warehouses":       {2021: 815, 2022: 838, 2023: 861, 2024: 890, 2025: 914},
    # comparable sales ex gas & FX (MD&A)
    "comp_sales_ex_gas_fx": {2023: 0.05, 2024: 0.06, 2025: 0.08},
    # one-offs added back for the margin trend (FY23: $391M charter-shipping charge)
    "unusual_items":    {2023: 391},
    # Q3 FY2026 10-Q (36 weeks to 10 May 2026, filed 3 Jun 2026) -> TTM = FY25 + YTD26 - YTD25
    "ytd_current": {"net_sales": 203_374, "membership_fees": 4_057, "operating_income": 7_884},
    "ytd_prior":   {"net_sales": 185_480, "membership_fees": 3_599, "operating_income": 7_042},
    "q_latest": {"membership_fees": 1_373, "weeks": 12},
    "paid_members_latest": 82.9,       # 10 May 2026
    "paid_members_year_ago": 79.6,     # 11 May 2025
    "warehouses_latest": 928,          # 10 May 2026
    # balance sheet for the equity bridge (10 May 2026 10-Q unless noted)
    "long_term_debt_total": 5_684,     # incl. current portion
    "finance_lease_liabilities": 1_479,  # FY25 10-K (not broken out in the 10-Q)
    "operating_lease_liabilities": 2_668,  # FY25 10-K, current + long-term
    "unvested_rsus_m": 2.035,          # 1,908k time-based + 127k performance RSUs
}


def _int_keys(d):
    """JSON turns int dict keys into strings - turn year keys back into ints."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            v = {int(kk) if str(kk).isdigit() else kk: vv for kk, vv in v.items()}
        out[k] = v
    return out


def load_fundamentals(use_cache=True):
    f = copy.deepcopy(SEC_FUNDAMENTALS)
    path = CACHE_DIR / "cost_fundamentals.json"
    if use_cache and path.exists():
        cached = _int_keys(json.loads(path.read_text()))
        for k, v in cached.items():
            if isinstance(v, dict) and isinstance(f.get(k), dict):
                f[k].update(v)
            else:
                f[k] = v
        f["_source"] = "SEC EDGAR (cached automated pull)"
    else:
        f["_source"] = "hard-coded from filings"
    return f


def load_cached_csv(name, **kwargs):
    path = CACHE_DIR / name
    return pd.read_csv(path, **kwargs) if path.exists() else None


def load_cached_json(name):
    path = CACHE_DIR / name
    return json.loads(path.read_text()) if path.exists() else None
