"""DCF engine.

Stage 1 (yrs 1-5): explicit segment build
    merchandise: warehouses x comps (or v2's growth fade) x merchandise margin
    membership:  members (renewal + sign-ups) x fee per member
    FCFF = EBIT(1-t) + D&A - capex - dNWC
Stage 2 (FADE_YEARS): growth fades from the yr5 rate to terminal, and the return
    on new capital fades from stage-1 incremental ROIC to TERMINAL_RONIC.
    FCFF = NOPAT * (1 - next-yr growth / RONIC)  (value-driver form)
Stage 3: value-driver terminal value, NOPAT_{N+1} * (1 - g/RONIC) / (WACC - g)

Every v3 change is behind a flag on Assumptions, and V2_BASE switches them all
off, so the bridge can walk v2 -> v3 one decision at a time.
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import wacc as W
from .config import (CAPEX_PER_OPENING_INFLATION, EQUITY_RISK_PREMIUM, EXEC_MIX_UPLIFT, FADE_YEARS,
                     FEE_HIKE_PCT, FEE_HIKE_YEAR, FORECAST_YEARS, MEMBERSHIP_FEE_CONTRIBUTION, MID_YEAR,
                     NET_OPENINGS_BASE, NET_OPENINGS_GROWTH, NEW_WAREHOUSE_PRODUCTIVITY, RENEWAL_RATE,
                     STAGE1_ROIIC_CAP, TAX_RATE, TERMINAL_GROWTH_RATE, TERMINAL_RONIC, TREND_CAPTURE_BASE,
                     WAREHOUSE_GROWTH_V2)


@dataclass(frozen=True)
class Assumptions:
    label: str = "Base"
    # structure
    segment_split: bool = True
    revenue_build: str = "warehouse"         # "warehouse" | "fade" (v2)
    capex_mode: str = "warehouse"            # "warehouse" (maintenance + per opening) | "pct" (v2)
    fade_years: int = FADE_YEARS             # stage 2 length; 0 = two-stage (v2)
    hold_years: float = 0                    # yrs a growth rate/ROIIC is held before fading (reverse DCF)
    hold_growth: float = None                # growth held during hold_years; None -> the yr5 rate
    terminal_method: str = "value_driver"    # "value_driver" | "gordon_fcff" (v1-style)
    mid_year: bool = MID_YEAR
    balance_sheet: str = "filings"           # "filings" | "snapshot" (v2: aggregator total debt)
    lease_adjusted: bool = True
    dilution: bool = True                    # add unvested RSUs to the share count
    # merchandise
    margin_mode: str = "trend"               # "flat_3y" | "trend" | "target"
    trend_capture: float = TREND_CAPTURE_BASE
    merch_margin_target_yr5: float = None
    comp_start: float = None                 # None -> drivers
    comp_long_run: float = None
    net_openings: float = NET_OPENINGS_BASE
    openings_growth: float = NET_OPENINGS_GROWTH
    new_wh_productivity: float = NEW_WAREHOUSE_PRODUCTIVITY
    # membership
    renewal_rate: float = RENEWAL_RATE
    signup_growth: float = None              # None -> follows warehouse growth; float = fixed (v2)
    exec_mix_uplift: float = EXEC_MIX_UPLIFT
    fee_hike_pct: float = FEE_HIKE_PCT
    fee_hike_year: int = FEE_HIKE_YEAR       # None -> no hike in the forecast
    # terminal
    ronic: float = TERMINAL_RONIC            # None -> RONIC = WACC (growth adds no value)


BASE = Assumptions()
V2_BASE = Assumptions(label="v2 base", revenue_build="fade", capex_mode="pct", fade_years=0, mid_year=False,
                      balance_sheet="snapshot", lease_adjusted=False, dilution=False,
                      signup_growth=WAREHOUSE_GROWTH_V2)


class Model:
    """Holds the drivers + market data so callers only vary assumptions/discount rate."""

    def __init__(self, drv, company, risk_free_rate):
        self.drv, self.company, self.rf = drv, company, risk_free_rate

    # --- balance sheet -------------------------------------------------------
    def debt(self, a):
        if a.balance_sheet == "snapshot":
            return self.company.get("total_debt") or 0
        d = self.drv["long_term_debt"] + self.drv["finance_leases"]
        return d + (self.drv["operating_leases"] if a.lease_adjusted else 0)

    def shares(self, a):
        return self.company["shares_out"] + (self.drv["unvested_rsus_m"] if a.dilution else 0)

    def wacc(self, a=BASE, beta=None, erp=EQUITY_RISK_PREMIUM):
        beta = self.company["beta"] if beta is None else beta
        return W.wacc(self.company["market_cap"], self.debt(a), beta, self.rf, erp)

    # --- valuation ------------------------------------------------------------
    def run(self, a=BASE, wacc=None, g=TERMINAL_GROWTH_RATE, beta=None, erp=EQUITY_RISK_PREMIUM):
        if wacc is None:
            wacc = self.wacc(a, beta, erp)["wacc"]
        if wacc <= g:
            raise ValueError("WACC must exceed terminal growth")
        s1 = stage_one(self.drv, self.company, a)
        return value(s1, self.drv, a, wacc, g, debt=self.debt(a), cash=self.company.get("cash_and_sti") or 0,
                     shares=self.shares(a), price=self.company["price"])

    def price(self, a=BASE, **kw):
        return self.run(a, **kw)["implied_share_price"]


def merch_margin_path(drv, a):
    t = np.arange(1, FORECAST_YEARS + 1)
    if a.margin_mode == "flat_3y":
        return np.full(FORECAST_YEARS, drv["merch_margin_3y_avg"])
    if a.margin_mode == "trend":
        return drv["ttm_merch_margin"] + drv["merch_margin_slope"] * a.trend_capture * t
    if a.margin_mode == "target":
        return np.linspace(drv["ttm_merch_margin"], a.merch_margin_target_yr5, FORECAST_YEARS + 1)[1:]
    raise ValueError(a.margin_mode)


def stage_one(drv, company, a):
    T = FORECAST_YEARS
    t = np.arange(1, T + 1)
    out = {"year": t}

    if a.segment_split:
        if a.revenue_build == "warehouse":
            comp = np.linspace(drv["comp_start"] if a.comp_start is None else a.comp_start,
                               drv["comp_long_run"] if a.comp_long_run is None else a.comp_long_run, T)
            openings = a.net_openings * (1 + a.openings_growth) ** (t - 1)
            wh = drv["warehouses_base"] + np.cumsum(openings)
            wh_prev = np.concatenate([[drv["warehouses_base"]], wh[:-1]])
            unit_growth = openings / wh_prev
            ns_growth = comp + a.new_wh_productivity * unit_growth
            out.update(comp=comp, openings=openings, warehouses=wh, unit_growth=unit_growth)
        else:
            ns_growth = np.linspace(drv["net_sales_growth_latest"], drv["net_sales_cagr_3y"], T)
            unit_growth = np.full(T, WAREHOUSE_GROWTH_V2)
            openings = None
        net_sales = drv["ttm_net_sales"] * np.cumprod(1 + ns_growth)

        # membership: members_t = members_{t-1} * renewal + sign-ups_t
        signup_g = unit_growth if a.signup_growth is None else np.full(T, a.signup_growth)
        members_prev, adds, fee = drv["members_base"], drv["gross_adds_base"], drv["fee_per_member_base"]
        half_hike = np.sqrt(1 + a.fee_hike_pct)
        members, fees_pm, fees = np.empty(T), np.empty(T), np.empty(T)
        for i in range(T):
            adds *= 1 + signup_g[i]
            m = members_prev * a.renewal_rate + adds
            fee *= 1 + a.exec_mix_uplift
            if a.fee_hike_year is not None and (i + 1) in (a.fee_hike_year, a.fee_hike_year + 1):
                fee *= half_hike           # ratable recognition: half the hike each year
            members[i], fees_pm[i], fees[i] = m, fee, (members_prev + m) / 2 * fee
            members_prev = m

        margin = merch_margin_path(drv, a)
        merch_ebit = net_sales * margin
        mem_ebit = fees * MEMBERSHIP_FEE_CONTRIBUTION
        revenue = net_sales + fees
        ebit = merch_ebit + mem_ebit
        out.update(net_sales_growth=ns_growth, net_sales=net_sales, paid_members_m=members,
                   fee_per_member=fees_pm, membership_fees=fees, merch_margin=margin,
                   merch_ebit=merch_ebit, membership_ebit=mem_ebit)
    else:
        growth = np.linspace(company["revenue_growth_ttm"], drv["revenue_cagr_3y"], T)
        revenue = drv["ttm_revenue"] * np.cumprod(1 + growth)
        ebit = revenue * drv["ebit_margin_3y_avg"]
        openings = None

    nopat0 = drv["ttm_ebit"] * (1 - TAX_RATE)
    if a.lease_adjusted:
        ebit = ebit + revenue * drv["lease_addback_pct"]
        nopat0 += drv["ttm_revenue"] * drv["lease_addback_pct"] * (1 - TAX_RATE)

    rev_prev = np.concatenate([[drv["ttm_revenue"]], revenue[:-1]])
    nopat = ebit * (1 - TAX_RATE)
    da = revenue * drv["da_pct"]
    if a.capex_mode == "warehouse" and openings is not None:
        # maintenance ~ D&A, plus all-in growth capex per net new warehouse
        capex = da + openings * drv["capex_per_opening_base"] * (1 + CAPEX_PER_OPENING_INFLATION) ** t
    else:
        capex = revenue * drv["capex_pct"]
    delta_nwc = (revenue - rev_prev) * drv["nwc_pct"]
    fcff = nopat + da - capex - delta_nwc

    net_investment = capex - da + delta_nwc
    roiic = (nopat[-1] - nopat0) / net_investment.sum() if net_investment.sum() > 0 else STAGE1_ROIIC_CAP
    out.update(revenue=revenue, revenue_growth=revenue / rev_prev - 1, ebit=ebit, ebit_margin=ebit / revenue,
               taxes=ebit * TAX_RATE, nopat=nopat, d_and_a=da, capex=capex, delta_nwc=delta_nwc, fcff=fcff,
               net_investment=net_investment, stage1_roiic=float(roiic), nopat0=nopat0)
    return out


def _stage_two_paths(g5, g, roiic, ronic_term, hold, fade):
    """growth and RONIC paths for stage 2: `hold` years flat at the yr5 values
    (fractional hold years are linearly interpolated by the caller), then a linear
    fade over `fade` years to terminal."""
    hold = int(hold)
    k = np.arange(1, fade + 1)
    g_path = np.concatenate([np.full(hold, g5), g5 + (g - g5) * k / fade]) if fade else np.full(hold, g5)
    r_path = (np.concatenate([np.full(hold, roiic), roiic + (ronic_term - roiic) * k / fade])
              if fade else np.full(hold, roiic))
    return g_path, r_path


def value(s1, drv, a, wacc, g, debt, cash, shares, price):
    hold = a.hold_years
    if hold != int(hold):   # interpolate fractional hold years (used by the CAP solver)
        lo = value(s1, drv, replace(a, hold_years=int(hold)), wacc, g, debt, cash, shares, price)
        hi = value(s1, drv, replace(a, hold_years=int(hold) + 1), wacc, g, debt, cash, shares, price)
        frac = hold - int(hold)
        out = dict(lo)
        for k in ("enterprise_value", "equity_value", "implied_share_price", "pv_terminal_value"):
            out[k] = lo[k] * (1 - frac) + hi[k] * frac
        out["pct_over_under"] = out["implied_share_price"] / price - 1
        return out

    T = FORECAST_YEARS
    ronic_term = wacc if a.ronic is None else a.ronic
    roiic = float(np.clip(s1["stage1_roiic"], min(ronic_term, STAGE1_ROIIC_CAP), STAGE1_ROIIC_CAP))
    g5 = float(s1["revenue_growth"][-1])
    g_start = g5 if a.hold_growth is None else a.hold_growth
    g_path, r_path = _stage_two_paths(g_start, g, roiic, ronic_term, hold, a.fade_years)
    n2 = len(g_path)

    # stage 2 cash flows: reinvestment this year funds next year's growth
    nopat2, fcff2 = np.empty(n2), np.empty(n2)
    nopat = s1["nopat"][-1]
    for i in range(n2):
        nopat *= 1 + g_path[i]
        g_next = g_path[i + 1] if i + 1 < n2 else g
        nopat2[i] = nopat
        fcff2[i] = nopat * (1 - g_next / r_path[i])

    N = T + n2
    years = np.arange(1, N + 1)
    fcff_all = np.concatenate([s1["fcff"], fcff2])
    shift = 0.5 if a.mid_year else 0.0
    dfs = (1 + wacc) ** -(years - shift)

    if a.terminal_method == "gordon_fcff":
        tv = fcff_all[-1] * (1 + g) / (wacc - g)
        nopat_last = nopat2[-1] if n2 else s1["nopat"][-1]
        reinvest = 1 - fcff_all[-1] / nopat_last
        term_ronic = g / reinvest if reinvest > 0 else np.inf
    else:
        nopat_last = nopat2[-1] if n2 else s1["nopat"][-1]
        reinvest = g / ronic_term
        tv = nopat_last * (1 + g) * (1 - reinvest) / (wacc - g)
        term_ronic = ronic_term
    pv_tv = tv * (1 + wacc) ** -(N - shift)
    pv_s1 = float((s1["fcff"] * dfs[:T]).sum())
    pv_s2 = float((fcff2 * dfs[T:]).sum())
    ev = pv_s1 + pv_s2 + pv_tv
    equity = ev - (debt - cash)
    per_share = equity / shares

    # exit multiple sanity check: TV / final-year EBITDA (D&A held at the yr5 ratio to EBIT)
    ebitda_ratio = (s1["ebit"][-1] + s1["d_and_a"][-1]) / s1["ebit"][-1]
    ebitda_N = nopat_last / (1 - TAX_RATE) * ebitda_ratio
    return {
        "assumptions": a, "stage1": s1, "stage2": {"growth": g_path, "ronic": r_path, "nopat": nopat2, "fcff": fcff2},
        "wacc": wacc, "terminal_growth_rate": g, "stage1_roiic_used": roiic, "yr5_growth": g5,
        "pv_stage1": pv_s1, "pv_stage2": pv_s2, "terminal_value": tv, "pv_terminal_value": pv_tv,
        "tv_share_of_ev": pv_tv / ev, "terminal_reinvestment_rate": reinvest, "terminal_ronic": term_ronic,
        "implied_exit_ev_ebitda": tv / ebitda_N, "horizon_years": N,
        "enterprise_value": ev, "debt": debt, "cash": cash, "net_debt": debt - cash, "equity_value": equity,
        "shares": shares, "implied_share_price": per_share, "current_price": price,
        "pct_over_under": per_share / price - 1,
    }


def stage1_frame(r):
    s1 = r["stage1"]
    cols = [c for c in ["net_sales_growth", "comp", "warehouses", "net_sales", "paid_members_m", "fee_per_member",
                        "membership_fees", "revenue", "revenue_growth", "merch_margin", "merch_ebit",
                        "membership_ebit", "ebit", "ebit_margin", "taxes", "nopat", "d_and_a", "capex",
                        "delta_nwc", "fcff"] if c in s1]
    return pd.DataFrame({c: s1[c] for c in cols}, index=pd.Index(s1["year"], name="Year"))


def full_frame(r):
    """stage 1 + stage 2 cash flows in one table (for the CSV / chart)."""
    s1, s2 = r["stage1"], r["stage2"]
    n1, n2 = len(s1["year"]), len(s2["fcff"])
    nopat1_prev = np.concatenate([[s1["nopat0"]], s1["nopat"][:-1]])
    return pd.DataFrame({
        "stage": [1] * n1 + [2] * n2,
        "nopat_growth": np.concatenate([s1["nopat"] / nopat1_prev - 1, s2["growth"]]),
        "ronic": np.concatenate([np.full(n1, np.nan), s2["ronic"]]),
        "nopat": np.concatenate([s1["nopat"], s2["nopat"]]),
        "fcff": np.concatenate([s1["fcff"], s2["fcff"]]),
    }, index=pd.Index(np.arange(1, n1 + n2 + 1), name="Year"))


def run_dcf_simple(company, wacc, g):
    """v1: blended revenue x flat 3yr-avg (OCF - capex) margin, Gordon growth TV.
    kept unchanged so the bridge starts from the number v1 actually printed."""
    rh, fh = company["revenue_history"], company["fcf_history"]
    yrs = sorted(rh)
    n = yrs[-1] - yrs[-4]
    end_growth = (rh[yrs[-1]] / rh[yrs[-4]]) ** (1 / n) - 1
    growth = np.linspace(company["revenue_growth_ttm"], end_growth, FORECAST_YEARS)
    margin = float(np.mean([fh[y] / rh[y] for y in sorted(set(rh) & set(fh))[-3:]]))
    fcf = company["revenue_ttm"] * np.cumprod(1 + growth) * margin
    dfs = (1 + wacc) ** -np.arange(1, FORECAST_YEARS + 1)
    tv = fcf[-1] * (1 + g) / (wacc - g)
    ev = (fcf * dfs).sum() + tv * dfs[-1]
    net_debt = (company.get("total_debt") or 0) - (company.get("cash_and_sti") or 0)
    return {"implied_share_price": (ev - net_debt) / company["shares_out"], "enterprise_value": ev,
            "fcf_margin": margin}
