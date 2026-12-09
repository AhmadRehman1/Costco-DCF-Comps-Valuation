"""Scenarios, the v1 -> v3 valuation bridge, reverse DCF, sensitivity grids and the beta panel."""

from dataclasses import replace

import numpy as np
import pandas as pd

from . import wacc as W
from .config import (BETA_GRID, BETA_PROVIDER_RANGE, EQUITY_RISK_PREMIUM, ERP_GRID, TERMINAL_GROWTH_RATE,
                     TERMINAL_RONIC)
from .dcf import BASE, V2_BASE, Assumptions, run_dcf_simple


def scenario_set():
    return {
        "Bear": Assumptions(label="Bear", margin_mode="flat_3y", renewal_rate=0.88, comp_long_run=0.03,
                            net_openings=22, fee_hike_year=None, ronic=None, fade_years=5),
        "Base": BASE,
        "Bull": Assumptions(label="Bull", trend_capture=1.0, renewal_rate=0.91, comp_long_run=0.05,
                            net_openings=32, fee_hike_pct=0.10, ronic=0.25, fade_years=15),
    }


def run_scenarios(model, g=TERMINAL_GROWTH_RATE):
    rows, results = [], {}
    for name, a in scenario_set().items():
        r = model.run(a, g=g)
        results[name] = r
        s1 = r["stage1"]
        rows.append({
            "Scenario": name,
            "Merch margin yr5": s1["merch_margin"][-1],
            "Long-run comp": a.comp_long_run if a.comp_long_run is not None else model.drv["comp_long_run"],
            "Net openings/yr": a.net_openings,
            "Renewal rate": a.renewal_rate,
            "Fee hike": f"{a.fee_hike_pct:.0%} in yr{a.fee_hike_year}" if a.fee_hike_year else "none",
            "Fade years": a.fade_years,
            "Terminal RONIC": r["terminal_ronic"],
            "Membership % of EBIT yr5": s1["membership_ebit"][-1] / s1["ebit"][-1],
            "Implied price": r["implied_share_price"],
            "vs market": r["pct_over_under"],
        })
    return pd.DataFrame(rows).set_index("Scenario"), results


def valuation_bridge(model, g=TERMINAL_GROWTH_RATE):
    """v1 -> v2 -> v3 one modelling decision at a time. each step keeps every
    earlier change, so the 'Change' column is that decision's marginal value."""
    v2_steps = [
        ("FCFF waterfall (EBIT-based)", replace(V2_BASE, segment_split=False, margin_mode="flat_3y",
                                                terminal_method="gordon_fcff")),
        ("+ segment split", replace(V2_BASE, margin_mode="flat_3y", terminal_method="gordon_fcff")),
        ("+ margin trend (50% capture)", replace(V2_BASE, terminal_method="gordon_fcff")),
        ("+ value-driver terminal value", V2_BASE),
    ]
    a = replace(V2_BASE, revenue_build="warehouse", capex_mode="warehouse", signup_growth=None)
    v3_steps = [("+ warehouse revenue & capex build", a)]
    a = replace(a, fade_years=BASE.fade_years)
    v3_steps.append(("+ three-stage fade (10yrs)", a))
    a = replace(a, mid_year=True)
    v3_steps.append(("+ mid-year discounting", a))
    a = replace(a, balance_sheet="filings", lease_adjusted=True, dilution=True)
    v3_steps.append(("+ filing debt, leases, RSU dilution", a))
    assert a == replace(BASE, label=a.label)

    rows = [{"Step": "v1: OCF-capex, flat FCF margin", "Version": "v1",
             "Implied price": run_dcf_simple(model.company, model.wacc(V2_BASE)["wacc"], g)["implied_share_price"]}]
    for version, steps in (("v2", v2_steps), ("v3", v3_steps)):
        for label, a in steps:
            rows.append({"Step": label, "Version": version, "Implied price": model.price(a, g=g)})
    df = pd.DataFrame(rows).set_index("Step")
    df["Change"] = df["Implied price"].diff()
    return df


# ---------------------------------------------------------------------------
# reverse DCF
# ---------------------------------------------------------------------------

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
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


CAP_GROWTH_RATES = (None, 0.07, 0.08, 0.09)   # None = the yr5 rate


def _cap_label(model, hg):
    return f"{model.run(BASE)['yr5_growth']:.1%} (yr5 rate)" if hg is None else f"{hg:.0%}"


def cap_curve(model, max_hold=50, g=TERMINAL_GROWTH_RATE):
    """implied price vs years a growth rate (at the stage-1 incremental ROIC) is
    held after yr5, before the 10-year fade starts - one curve per growth rate"""
    return pd.DataFrame({_cap_label(model, hg): [model.price(replace(BASE, hold_years=h, hold_growth=hg), g=g)
                                                  for h in range(max_hold + 1)] for hg in CAP_GROWTH_RATES},
                        index=pd.Index(range(max_hold + 1), name="Hold years"))


def implied_hold_years(model, hold_growth=None, g=TERMINAL_GROWTH_RATE, cap=400):
    """years of `hold_growth` needed after yr5 for the DCF to hit the market price.
    returns (years or None, price if held forever-ish) - when growth < WACC the
    value converges, so some growth rates can't justify the price at any horizon."""
    price = model.company["price"]
    fn = lambda h: model.price(replace(BASE, hold_years=h, hold_growth=hold_growth), g=g)
    hi = 1
    while fn(hi) < price and hi < cap:
        hi *= 2
    if fn(hi) < price:
        return None, fn(cap)
    return solve_bisect(fn, 0, hi, price, tol=1e-3), None


def reverse_dcf(model, g=TERMINAL_GROWTH_RATE):
    """What does the market price imply, holding everything else at base case?"""
    price = model.company["price"]
    base_w = model.wacc(BASE)
    out = {}

    out["implied_wacc"] = solve_bisect(lambda w: model.price(BASE, wacc=w, g=g), g + 0.002, 0.20, price)
    out["implied_beta"] = (W.implied_beta_from_wacc(out["implied_wacc"], base_w, model.rf)
                           if out["implied_wacc"] is not None else None)
    out["implied_merch_margin_yr5"] = solve_bisect(
        lambda m: model.price(replace(BASE, margin_mode="target", merch_margin_target_yr5=m), g=g), 0.0, 0.15, price)
    out["implied_terminal_ronic"] = solve_bisect(
        lambda r: model.price(replace(BASE, ronic=r), g=g), g + 0.001, 50.0, price)
    out["price_at_infinite_ronic"] = model.price(replace(BASE, ronic=1e9), g=g)

    # implied competitive advantage period: years of X% growth (at the stage-1
    # incremental ROIC) after yr5, before the 10-year fade
    r = model.run(BASE, g=g)
    out["yr5_growth"] = r["yr5_growth"]
    out["stage1_roiic"] = r["stage1_roiic_used"]
    cap = {}
    for hg in CAP_GROWTH_RATES:
        yrs, limit = implied_hold_years(model, hg, g)
        cap[_cap_label(model, hg)] = {"hold_years": yrs,
                                      "total_years_above_terminal": 5 + yrs + BASE.fade_years if yrs is not None else None,
                                      "max_price_if_never_reached": limit}
    out["cap_table"] = pd.DataFrame(cap).T.rename_axis("Growth held")
    return out


# ---------------------------------------------------------------------------
# sensitivity grids + beta panel
# ---------------------------------------------------------------------------

def wacc_g_grid(model, wacc_range, g_values, a=BASE):
    base_w = model.wacc(a)["wacc"]
    waccs = base_w + wacc_range
    grid = pd.DataFrame(index=[f"{w:.2%}" for w in waccs], columns=[f"{g:.2%}" for g in g_values], dtype=float)
    for w in waccs:
        for g in g_values:
            if w > g:
                grid.loc[f"{w:.2%}", f"{g:.2%}"] = model.price(a, wacc=w, g=g)
    grid.index.name, grid.columns.name = "WACC", "Terminal Growth Rate"
    return grid


def beta_erp_grid(model, a=BASE):
    grid = pd.DataFrame(index=[f"{b:.2f}" for b in BETA_GRID], columns=[f"{e:.1%}" for e in ERP_GRID], dtype=float)
    for b in BETA_GRID:
        for e in ERP_GRID:
            grid.loc[f"{b:.2f}", f"{e:.1%}"] = model.price(a, beta=b, erp=e)
    grid.index.name, grid.columns.name = "Beta", "Equity risk premium"
    return grid


def fade_ronic_grid(model, fades=(5, 10, 15, 20), ronics=(None, 0.10, 0.15, 0.20, 0.25)):
    grid = pd.DataFrame(index=[f"{f} yrs" for f in fades],
                        columns=["= WACC" if r is None else f"{r:.0%}" for r in ronics], dtype=float)
    for f in fades:
        for r in ronics:
            grid.loc[f"{f} yrs", "= WACC" if r is None else f"{r:.0%}"] = model.price(replace(BASE, fade_years=f, ronic=r))
    grid.index.name, grid.columns.name = "Fade period", "Terminal RONIC"
    return grid


def beta_panel(model, peers, peer_betas=None, regression=None):
    reported = model.company["beta"]
    bottom_up, peer_table = W.bottom_up_beta(peers, model.company, peer_betas)
    estimates = [("Provider low end", BETA_PROVIDER_RANGE[0]),
                 ("Bottom-up (peer median, relevered)", bottom_up),
                 ("Reported 5Y monthly", reported),
                 ("Blume-adjusted", W.blume_adjust(reported)),
                 ("Provider high end", BETA_PROVIDER_RANGE[1])]
    for label, b in (regression or {}).items():
        if b is not None:
            estimates.append((label, b))
    rows = []
    for label, b in estimates:
        w = model.wacc(BASE, beta=b)
        r = model.run(BASE, wacc=w["wacc"])
        rows.append({"Estimate": label, "Beta": b, "Cost of equity": w["cost_of_equity"], "WACC": w["wacc"],
                     "Implied price": r["implied_share_price"], "vs market": r["pct_over_under"]})
    return pd.DataFrame(rows).set_index("Estimate").sort_values("Beta"), peer_table, bottom_up
