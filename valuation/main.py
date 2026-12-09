"""Runs the whole valuation and writes charts/CSVs to results/."""

import argparse
import copy
import json

import pandas as pd

from . import analysis, charts, comps, montecarlo
from .config import (AS_OF_DATE, BETA_PROVIDER_RANGE, COMPOUNDER_TICKERS, MC_DRAWS, PEER_TICKERS, RESULTS_DIR,
                     TARGET_TICKER, TERMINAL_GROWTH_RATE, WACC_SENSITIVITY_RANGE,
                     TERMINAL_GROWTH_SENSITIVITY_VALUES)
from .data import FALLBACK_DATA, load_cached_csv, load_cached_json, load_fundamentals
from .dcf import BASE, V2_BASE, Model, full_frame, run_dcf_simple, stage1_frame
from .history import build_history, derive_drivers
from .market import fetch_live_snapshot, regression_beta
from .wacc import blume_adjust


def build_market_inputs(live=False, use_cache=True):
    """market data as of AS_OF_DATE: the snapshot, with the price and betas
    replaced by the cached Yahoo pull when it exists (verifiable, point-in-time).
    --live swaps in today's market data instead."""
    company = copy.deepcopy(FALLBACK_DATA[TARGET_TICKER])
    peers = {t: copy.deepcopy(FALLBACK_DATA[t]) for t in PEER_TICKERS}
    rf, source = FALLBACK_DATA["risk_free_rate"], f"snapshot {AS_OF_DATE}"
    close = load_cached_csv("prices_close.csv", index_col=0, parse_dates=True) if use_cache else None
    adj = load_cached_csv("prices_adjclose.csv", index_col=0, parse_dates=True) if use_cache else None
    reg = {}

    if close is not None and not live:
        px = float(close[TARGET_TICKER].dropna()[lambda s: s.index <= pd.Timestamp(AS_OF_DATE)].iloc[-1])
        net_debt_snapshot = company["enterprise_value"] - company["market_cap"]
        ratio = px / company["price"]
        company.update(price=px, market_cap=px * company["shares_out"],
                       trailing_pe=company["trailing_pe"] * ratio, forward_pe=company["forward_pe"] * ratio,
                       price_to_sales=company["price_to_sales"] * ratio)
        company["enterprise_value"] = company["market_cap"] + net_debt_snapshot
        company["ev_ebitda"] = company["enterprise_value"] / company["ebitda_ttm"]
        source = f"Yahoo close {AS_OF_DATE}"
    if adj is not None:
        reg = {"Regression 5Y monthly": regression_beta(adj, TARGET_TICKER, AS_OF_DATE, 5, "ME"),
               "Regression 2Y weekly": regression_beta(adj, TARGET_TICKER, AS_OF_DATE, 2, "W-FRI")}
    cached_rf = load_cached_json("risk_free.json") if use_cache else None
    if cached_rf and not live:
        rf = cached_rf["rate"]

    if live:
        for t, d in [(TARGET_TICKER, company)] + list(peers.items()):
            snap = fetch_live_snapshot(t)
            if snap:
                d.update(snap)
        source = "yfinance live (fundamentals still as of the latest cached filings)"
    peer_betas = ({t: regression_beta(adj, t, AS_OF_DATE, 5, "ME") for t in PEER_TICKERS}
                  if adj is not None and not live else None)
    return company, peers, rf, reg, peer_betas, close, source


def pct(df, cols):
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(lambda v: f"{v:.2%}" if pd.notna(v) else "")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Costco DCF + comps valuation")
    p.add_argument("--refresh-data", action="store_true", help="re-pull SEC/Yahoo/FRED data into data/cache")
    p.add_argument("--live", action="store_true", help="use today's market data instead of the as-of snapshot")
    p.add_argument("--no-cache", action="store_true", help="ignore data/cache and use only hard-coded data")
    p.add_argument("--draws", type=int, default=MC_DRAWS, help="Monte Carlo draws")
    args = p.parse_args(argv)

    if args.refresh_data:
        from .refresh import refresh_all
        refresh_all()

    use_cache = not args.no_cache
    g = TERMINAL_GROWTH_RATE
    print(f"Equity valuation: {TARGET_TICKER} (as of {AS_OF_DATE})\n")

    print("[1/9] data...")
    f = load_fundamentals(use_cache)
    company, peers, rf, reg_betas, peer_betas, close, mkt_source = build_market_inputs(args.live, use_cache)
    price = company["price"]
    print(f"  fundamentals: {f['_source']}\n  market: {mkt_source}  price ${price:,.2f}  rf {rf:.2%}")

    print("\n[2/9] historical analysis (10-K)...")
    hist = build_history(f)
    drv = derive_drivers(hist, f)
    print(pct(hist[["revenue", "fee_share_of_ebit", "merch_margin_norm", "nwc_pct", "capex_pct", "roic",
                    "warehouses", "growth_capex_per_opening"]],
              ["fee_share_of_ebit", "merch_margin_norm", "nwc_pct", "capex_pct", "roic"]).round(0).to_string())
    print(f"  TTM revenue ${drv['ttm_revenue']:,.0f}M, merch margin {drv['ttm_merch_margin']:.2%}, "
          f"trend {drv['merch_margin_slope'] * 1e4:+.1f}bps/yr, growth capex/opening ${drv['capex_per_opening_base']:,.0f}M")

    model = Model(drv, company, rf)
    w = model.wacc(BASE)
    print(f"\n[3/9] WACC: beta {w['beta']:.2f}, Ke {w['cost_of_equity']:.2%}, Kd(at) {w['cost_of_debt_aftertax']:.2%}, "
          f"D/V {w['weight_debt']:.1%} -> {w['wacc']:.2%}")

    print("\n[4/9] DCF base case (three-stage)...")
    base = model.run(BASE, g=g)
    print(stage1_frame(base)[["net_sales", "membership_fees", "revenue", "merch_margin", "ebit", "nopat", "capex",
                              "delta_nwc", "fcff"]].T.round(3).to_string())
    print(f"  stage-1 ROIIC {base['stage1_roiic_used']:.1%}, yr5 growth {base['yr5_growth']:.2%} -> fades over "
          f"{BASE.fade_years}yrs to {g:.1%}")
    print(f"  PV stage 1 ${base['pv_stage1']:,.0f}M + stage 2 ${base['pv_stage2']:,.0f}M + TV ${base['pv_terminal_value']:,.0f}M "
          f"({base['tv_share_of_ev']:.0%}) = EV ${base['enterprise_value']:,.0f}M")
    print(f"  net debt ${base['net_debt']:,.0f}M (incl. leases), {base['shares']:.1f}M diluted shares")
    print(f"  implied price ${base['implied_share_price']:,.2f} vs ${price:,.2f} ({base['pct_over_under']:+.1%})")

    print("\n[5/9] valuation bridge + scenarios...")
    bridge = analysis.valuation_bridge(model, g)
    print(bridge.round(2).to_string())
    scen, _ = analysis.run_scenarios(model, g)
    print(pct(scen, ["Merch margin yr5", "Long-run comp", "Renewal rate", "Terminal RONIC",
                     "Membership % of EBIT yr5", "vs market"]).round(2).to_string())

    print("\n[6/9] beta...")
    beta_df, peer_beta_table, bottom_up = analysis.beta_panel(model, peers, peer_betas, reg_betas)
    print(peer_beta_table.round(3).to_string())
    print(pct(beta_df, ["Cost of equity", "WACC", "vs market"]).round(2).to_string())
    be_grid = analysis.beta_erp_grid(model)

    print("\n[7/9] reverse DCF...")
    rev = analysis.reverse_dcf(model, g)
    curve = analysis.cap_curve(model)
    fmt = lambda v, s: s.format(v) if v is not None else "not reachable"
    print(f"  implied WACC {fmt(rev['implied_wacc'], '{:.2%}')} -> beta {fmt(rev['implied_beta'], '{:.2f}')}")
    print(f"  implied yr5 merch margin {fmt(rev['implied_merch_margin_yr5'], '{:.2%}')} (TTM {drv['ttm_merch_margin']:.2%})")
    print(f"  implied terminal RONIC {fmt(rev['implied_terminal_ronic'], '{:.0%}')} "
          f"(RONIC -> inf gives ${rev['price_at_infinite_ronic']:,.0f})")
    print(f"  implied competitive advantage period (growth held after yr5 at {rev['stage1_roiic']:.0%} ROIIC, "
          f"then 10yr fade):")
    print(rev["cap_table"].astype(float).round(1).to_string())

    print(f"\n[8/9] Monte Carlo ({args.draws:,} draws)...")
    beta_range = (min(bottom_up, BETA_PROVIDER_RANGE[0]), blume_adjust(company["beta"]))
    mc = montecarlo.run_monte_carlo(model, beta_range, n=args.draws)
    mc_sum, mc_drv = montecarlo.summarise(mc, price)
    print(f"  P10 ${mc_sum['p10']:,.0f} / P50 ${mc_sum['p50']:,.0f} / P90 ${mc_sum['p90']:,.0f}, max ${mc_sum['max']:,.0f}; "
          f"P(value >= market) = {mc_sum['prob_above_market']:.2%}")
    print(mc_drv.round(2).to_string())

    print("\n[9/9] comps...")
    rc = comps.retail_comps(TARGET_TICKER, company, peers)
    print(rc["table"].round(2).to_string())
    for m, prem in rc["premium_vs_median"].items():
        print(f"  {abs(prem):.0%} {'premium' if prem > 0 else 'discount'} to retail peer median on {m}")
    pe_stats, pit, reg, implied_mult = None, None, None, None
    peer_fund = load_cached_csv("peer_fundamentals.csv") if use_cache else None
    eps_hist = load_cached_csv("cost_eps_ttm.csv", index_col=0) if use_cache else None
    eps_now = price / company["trailing_pe"]
    if eps_hist is not None and close is not None:
        pe_hist = comps.pe_history(close, eps_hist["eps_ttm"].dropna(), TARGET_TICKER, AS_OF_DATE)
        pe_stats = comps.pe_band_stats(pe_hist)
        eps_now = pe_stats["eps_ttm"]
        print(f"  own P/E: {pe_stats['current']:.1f}x now vs 10y median {pe_stats['median']:.1f}x "
              f"(IQR {pe_stats['p25']:.1f}-{pe_stats['p75']:.1f}x), {pe_stats['current_percentile']:.0%} percentile")
    implied_mult = comps.implied_prices_from_multiples(company, base["shares"], base["net_debt"], eps_now,
                                                       drv["ttm_revenue"], rc["peer_quartiles"])
    print(implied_mult.round(0).to_string())
    if peer_fund is not None and close is not None:
        pit = comps.point_in_time_table(peer_fund, close, AS_OF_DATE, PEER_TICKERS, COMPOUNDER_TICKERS, TARGET_TICKER)
        reg = comps.pe_growth_regression(pit, TARGET_TICKER)
        print(pct(pit, ["Revenue growth", "Operating margin"]).round(2).to_string())
        print(f"  P/E ~ growth across 9 peers: R² {reg['r2']:.2f}; COST fitted {reg['cost_fitted_pe']:.1f}x "
              f"vs actual {reg['cost_actual_pe']:.1f}x")

    # --- charts + CSVs ---------------------------------------------------------
    sens = analysis.wacc_g_grid(model, WACC_SENSITIVITY_RANGE, TERMINAL_GROWTH_SENSITIVITY_VALUES)
    fr_grid = analysis.fade_ronic_grid(model)
    frame = full_frame(base)
    charts.heatmap(sens, f"{TARGET_TICKER} base case: WACC x terminal growth", "sensitivity_heatmap.png", price)
    charts.heatmap(be_grid, f"{TARGET_TICKER} implied price: beta x equity risk premium", "beta_erp_heatmap.png", price)
    charts.heatmap(fr_grid, f"{TARGET_TICKER} implied price: fade length x terminal RONIC", "fade_ronic_heatmap.png", price)
    charts.comps_chart(rc, TARGET_TICKER)
    charts.stage1_chart(base, TARGET_TICKER)
    charts.three_stage_chart(frame, base, TARGET_TICKER)
    charts.segment_history(hist, TARGET_TICKER)
    charts.bridge_chart(bridge, price, TARGET_TICKER)
    v1 = bridge["Implied price"].iloc[0]
    v2 = bridge.loc["+ value-driver terminal value", "Implied price"]
    charts.scenario_chart(scen, v1, v2, price, TARGET_TICKER)
    charts.beta_chart(beta_df, price, rev["implied_beta"], TARGET_TICKER)
    charts.cap_chart(curve, price, rev["cap_table"], TARGET_TICKER)
    charts.mc_hist(mc, mc_sum, price, TARGET_TICKER)
    charts.mc_drivers(mc_drv, TARGET_TICKER)

    ff = [("DCF scenarios (bear - bull)", scen["Implied price"].min(), scen["Implied price"].max(),
           base["implied_share_price"]),
          ("Monte Carlo P10 - P90", mc_sum["p10"], mc_sum["p90"], mc_sum["p50"]),
          ("DCF across beta estimates", beta_df["Implied price"].min(), beta_df["Implied price"].max(), None)]
    for m in ["P/E", "EV/EBITDA", "P/S"]:
        ff.append((f"Retail peers {m} (25th-75th pct)", implied_mult[m].min(), implied_mult[m].max(),
                   implied_mult.loc[0.5, m]))
    if pit is not None:
        cp = pit[pit["Group"] == "Compounder"]["P/E"]
        ff.append(("Compounders P/E (25th-75th pct)", cp.quantile(0.25) * eps_now, cp.quantile(0.75) * eps_now,
                   cp.median() * eps_now))
    if pe_stats is not None:
        ff.append(("COST own 10y P/E (25th-75th pct)", pe_stats["p25"] * eps_now, pe_stats["p75"] * eps_now,
                   pe_stats["median"] * eps_now))
        charts.pe_history_chart(pe_hist, pe_stats, TARGET_TICKER)
    if reg is not None:
        charts.regression_chart(pit, reg, TARGET_TICKER)
    charts.football_field(ff, price, TARGET_TICKER)

    RESULTS_DIR.mkdir(exist_ok=True)
    sens.to_csv(RESULTS_DIR / "sensitivity_table.csv")
    be_grid.to_csv(RESULTS_DIR / "beta_erp_table.csv")
    fr_grid.to_csv(RESULTS_DIR / "fade_ronic_table.csv")
    rc["table"].to_csv(RESULTS_DIR / "comps_table.csv")
    implied_mult.to_csv(RESULTS_DIR / "comps_implied_prices.csv")
    stage1_frame(base).to_csv(RESULTS_DIR / "dcf_projection_base.csv")
    frame.to_csv(RESULTS_DIR / "dcf_three_stage_cashflows.csv")
    hist.to_csv(RESULTS_DIR / "historical_analysis.csv")
    bridge.to_csv(RESULTS_DIR / "valuation_bridge.csv")
    scen.to_csv(RESULTS_DIR / "scenarios.csv")
    beta_df.to_csv(RESULTS_DIR / "beta_panel.csv")
    curve.to_csv(RESULTS_DIR / "implied_duration_curve.csv")
    rev["cap_table"].to_csv(RESULTS_DIR / "implied_competitive_advantage.csv")
    pd.Series({k: v for k, v in rev.items() if k != "cap_table"}).to_csv(RESULTS_DIR / "reverse_dcf.csv",
                                                                         header=["value"])
    pd.Series(mc_sum).to_csv(RESULTS_DIR / "monte_carlo_summary.csv", header=["value"])
    mc_drv.to_csv(RESULTS_DIR / "monte_carlo_drivers.csv")
    pd.DataFrame(ff, columns=["Method", "Low", "High", "Central"]).to_csv(RESULTS_DIR / "football_field.csv", index=False)
    if pit is not None:
        pit.to_csv(RESULTS_DIR / "comps_point_in_time.csv")
        pd.Series(reg).to_csv(RESULTS_DIR / "comps_pe_growth_regression.csv", header=["value"])
    if pe_stats is not None:
        pe_hist.to_csv(RESULTS_DIR / "pe_history.csv")
    for old in ["fcf_projection.csv"]:
        (RESULTS_DIR / old).unlink(missing_ok=True)

    summary = {"as_of": AS_OF_DATE, "price": price, "v1": v1, "v2": v2, "v3_base": base["implied_share_price"],
               "bear": scen.loc["Bear", "Implied price"], "bull": scen.loc["Bull", "Implied price"],
               "mc_p10": mc_sum["p10"], "mc_p50": mc_sum["p50"], "mc_p90": mc_sum["p90"],
               "mc_prob_above_market": mc_sum["prob_above_market"],
               **{k: v for k, v in rev.items() if k != "cap_table"},
               "cap_hold_years": rev["cap_table"]["hold_years"].to_dict()}
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\ndone - charts/CSVs in ./results/")
    return {"model": model, "base": base, "bridge": bridge, "scenarios": scen, "beta_panel": beta_df,
            "reverse_dcf": rev, "monte_carlo": mc_sum, "summary": summary}


if __name__ == "__main__":
    main()
