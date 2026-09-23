import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
 
# ---------------------------------------------------------------------------
# Config / assumptions
# ---------------------------------------------------------------------------
 
TARGET_TICKER = "COST"
PEER_TICKERS = ["WMT", "TGT", "BJ", "KR"]
AS_OF_DATE = "2026-09-23"
 
FORECAST_YEARS = 5
 
# growth fades from TTM growth (yr1) down to 3yr historical CAGR (yr5)
# instead of holding one flat rate - see README for why
 
TERMINAL_GROWTH_RATE = 0.025   # gordon growth, ~long run GDP/inflation, 2-3% is standard
EQUITY_RISK_PREMIUM = 0.045    # Damodaran implied ERP, mid-2026
AA_CREDIT_SPREAD = 0.005       # COST is S&P AA rated, so a small spread over rf
TAX_RATE = 0.25                # COST's effective rate has run ~24-26% recently
 
WACC_SENSITIVITY_RANGE = np.arange(-0.010, 0.0101, 0.005)
TERMINAL_GROWTH_SENSITIVITY_VALUES = np.array([0.015, 0.020, 0.025, 0.030])
 
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
 
# fallback dataset, $ millions unless noted. sources: StockAnalysis.com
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
        "ebit_history": {2021: 6_792, 2022: 7_911, 2023: 8_505, 2024: 9_285, 2025: 10_383},
        "da_history": {2021: 1_781, 2022: 1_900, 2023: 2_077, 2024: 2_237, 2025: 2_426},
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
 
 
# ---------------------------------------------------------------------------
# Data pull
# ---------------------------------------------------------------------------
 
def fetch_live_data(ticker):
    """Try yfinance. Returns None on failure/missing data so caller can
    fall back instead of crashing - yfinance's free endpoints get rate
    limited/blocked fairly often."""
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        info = t.info
        if not info or (info.get("regularMarketPrice") is None and info.get("currentPrice") is None):
            return None
 
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        shares_out = info.get("sharesOutstanding", 0) / 1e6 if info.get("sharesOutstanding") else None
 
        data = {
            "name": info.get("longName", ticker),
            "price": price,
            "shares_out": shares_out,
            "market_cap": info.get("marketCap", 0) / 1e6 if info.get("marketCap") else None,
            "beta": info.get("beta"),
            "total_debt": info.get("totalDebt", 0) / 1e6 if info.get("totalDebt") else None,
            "cash_and_sti": info.get("totalCash", 0) / 1e6 if info.get("totalCash") else None,
            "trailing_pe": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "ev_ebitda": info.get("enterpriseToEbitda"),
            "price_to_sales": info.get("priceToSalesTrailing12Months"),
            "enterprise_value": info.get("enterpriseValue", 0) / 1e6 if info.get("enterpriseValue") else None,
            "ebitda_ttm": info.get("ebitda", 0) / 1e6 if info.get("ebitda") else None,
            "revenue_ttm": info.get("totalRevenue", 0) / 1e6 if info.get("totalRevenue") else None,
            "revenue_growth_ttm": info.get("revenueGrowth"),
        }
 
        try:
            financials = t.financials
            cashflow = t.cashflow
            revenue_row = financials.loc["Total Revenue"]
            ocf_row = cashflow.loc["Operating Cash Flow"]
            capex_row = cashflow.loc["Capital Expenditure"]
 
            revenue_history, fcf_history = {}, {}
            for col in revenue_row.index:
                yr = col.year
                revenue_history[yr] = revenue_row[col] / 1e6
                if col in ocf_row.index and col in capex_row.index:
                    fcf_history[yr] = (ocf_row[col] + capex_row[col]) / 1e6  # capex already negative
            data["revenue_history"] = revenue_history
            data["fcf_history"] = fcf_history
        except Exception:
            data["revenue_history"] = {}
            data["fcf_history"] = {}
 
        ok = (data["price"] and data["beta"]
              and len(data.get("revenue_history", {})) >= 2
              and len(data.get("fcf_history", {})) >= 2)
        return data if ok else None
 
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
 
 
def compute_wacc(company_data, risk_free_rate):
    beta = company_data["beta"]
    market_cap = company_data["market_cap"]
    total_debt = company_data.get("total_debt") or 0
 
    ke = compute_cost_of_equity(beta, risk_free_rate, EQUITY_RISK_PREMIUM)
    kd_at = compute_cost_of_debt(risk_free_rate, AA_CREDIT_SPREAD, TAX_RATE)
 
    total_capital = market_cap + total_debt
    w_e = market_cap / total_capital
    w_d = total_debt / total_capital
    wacc = w_e * ke + w_d * kd_at
 
    return {
        "cost_of_equity": ke,
        "cost_of_debt_pretax": risk_free_rate + AA_CREDIT_SPREAD,
        "cost_of_debt_aftertax": kd_at,
        "weight_equity": w_e,
        "weight_debt": w_d,
        "wacc": wacc,
    }
 
 
# ---------------------------------------------------------------------------
# DCF
# ---------------------------------------------------------------------------
 
def historical_revenue_cagr(revenue_history, years=3):
    """(end/start)^(1/n) - 1, smooths out any one noisy year"""
    yrs = sorted(revenue_history.keys())[-(years + 1):]
    start_val, end_val = revenue_history[yrs[0]], revenue_history[yrs[-1]]
    n = yrs[-1] - yrs[0]
    return (end_val / start_val) ** (1 / n) - 1
 
 
def historical_fcf_margin(revenue_history, fcf_history, years=3):
    """avg FCF/revenue over last N years - used instead of a full
    EBIT->NOPAT->+D&A->-capex->-NWC build, which needs more granular data
    than this pulls in. held flat rather than assuming further margin
    expansion, which is the conservative call - see README."""
    common_years = sorted(set(revenue_history) & set(fcf_history))[-years:]
    margins = [fcf_history[y] / revenue_history[y] for y in common_years]
    return float(np.mean(margins))
 
 
def build_growth_path(start_growth, end_growth, n_years):
    return np.linspace(start_growth, end_growth, n_years)
 
 
def run_dcf(company_data, wacc, terminal_growth_rate, verbose=True):
    revenue_history = company_data["revenue_history"]
    fcf_history = company_data["fcf_history"]
    revenue_base = company_data.get("revenue_ttm") or revenue_history[max(revenue_history)]
 
    start_growth = company_data.get("revenue_growth_ttm") or historical_revenue_cagr(revenue_history, 1)
    end_growth = historical_revenue_cagr(revenue_history, min(3, len(revenue_history) - 1))
    growth_path = build_growth_path(start_growth, end_growth, FORECAST_YEARS)
 
    fcf_margin = historical_fcf_margin(revenue_history, fcf_history, years=3)
 
    years = list(range(1, FORECAST_YEARS + 1))
    projected_revenue, projected_fcf = [], []
    rev = revenue_base
    for g in growth_path:
        rev = rev * (1 + g)
        projected_revenue.append(rev)
        projected_fcf.append(rev * fcf_margin)
 
    discount_factors = [1 / (1 + wacc) ** yr for yr in years]
    pv_fcf = [fcf * df for fcf, df in zip(projected_fcf, discount_factors)]
 
    # gordon growth terminal value as of end of yr5, discounted back w/ same yr5 factor
    terminal_value_yr5 = projected_fcf[-1] * (1 + terminal_growth_rate) / (wacc - terminal_growth_rate)
    pv_terminal_value = terminal_value_yr5 * discount_factors[-1]
 
    enterprise_value = sum(pv_fcf) + pv_terminal_value
 
    net_debt = (company_data.get("total_debt") or 0) - (company_data.get("cash_and_sti") or 0)
    equity_value = enterprise_value - net_debt
    shares_out = company_data["shares_out"]
    implied_share_price = equity_value / shares_out
 
    current_price = company_data["price"]
    pct_over_under = implied_share_price / current_price - 1
 
    result = {
        "years": years, "growth_path": growth_path, "fcf_margin": fcf_margin,
        "projected_revenue": projected_revenue, "projected_fcf": projected_fcf,
        "discount_factors": discount_factors, "pv_fcf": pv_fcf,
        "terminal_value_yr5": terminal_value_yr5, "pv_terminal_value": pv_terminal_value,
        "enterprise_value": enterprise_value, "net_debt": net_debt,
        "equity_value": equity_value, "shares_out": shares_out,
        "implied_share_price": implied_share_price, "current_price": current_price,
        "pct_over_under": pct_over_under, "wacc": wacc, "terminal_growth_rate": terminal_growth_rate,
    }
    if verbose:
        print(f"\n  growth fade: {growth_path[0]:.2%} (yr1) -> {growth_path[-1]:.2%} (yr5)")
        print(f"  FCF margin (3yr avg): {fcf_margin:.2%}")
        print(f"  PV(FCF yrs 1-5): ${sum(pv_fcf):,.0f}M")
        print(f"  PV(terminal value): ${pv_terminal_value:,.0f}M")
        print(f"  implied EV: ${enterprise_value:,.0f}M")
        print(f"  net debt: ${net_debt:,.0f}M")
        print(f"  implied equity value: ${equity_value:,.0f}M")
        print(f"  implied share price: ${implied_share_price:,.2f}")
        print(f"  current price: ${current_price:,.2f}")
        verdict = "undervalued" if pct_over_under > 0 else "overvalued"
        print(f"  DCF says {verdict} by {abs(pct_over_under):.1%}")
    return result
 
 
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
 
    peer_tickers = list(peers_data.keys())
    peer_df = df.loc[peer_tickers]
    medians = peer_df[["P/E", "EV/EBITDA", "P/S"]].median()
    means = peer_df[["P/E", "EV/EBITDA", "P/S"]].mean()
 
    target_row = df.loc[target_ticker]
    premium_vs_median = {m: target_row[m] / medians[m] - 1 for m in ["P/E", "EV/EBITDA", "P/S"]}
 
    return {"table": df, "peer_median": medians, "peer_mean": means, "premium_vs_median": premium_vs_median}
 
 
# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------
 
def run_sensitivity(company_data, base_wacc, wacc_range, terminal_growth_values):
    wacc_values = base_wacc + wacc_range
    grid = pd.DataFrame(index=[f"{w:.2%}" for w in wacc_values],
                         columns=[f"{g:.2%}" for g in terminal_growth_values], dtype=float)
    for w in wacc_values:
        for g in terminal_growth_values:
            if w <= g:  # perpetuity formula breaks if wacc <= g
                grid.loc[f"{w:.2%}", f"{g:.2%}"] = np.nan
                continue
            result = run_dcf(company_data, wacc=w, terminal_growth_rate=g, verbose=False)
            grid.loc[f"{w:.2%}", f"{g:.2%}"] = result["implied_share_price"]
    grid.index.name = "WACC"
    grid.columns.name = "Terminal Growth Rate"
    return grid
 
 
# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
 
def plot_sensitivity_heatmap(grid, target_ticker, current_price):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(grid.astype(float), annot=True, fmt=".0f", cmap="RdYlGn",
                center=current_price, cbar_kws={"label": "Implied share price ($)"},
                linewidths=0.5, ax=ax)
    ax.set_title(f"{target_ticker} DCF sensitivity vs current price ${current_price:,.2f}")
    ax.set_xlabel("Terminal Growth Rate")
    ax.set_ylabel("WACC")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sensitivity_heatmap.png", dpi=150)
    plt.close(fig)
 
 
def plot_comps_chart(comps_result, target_ticker):
    df = comps_result["table"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    metrics = ["P/E", "EV/EBITDA", "P/S"]
    colors = ["#C0392B" if t == target_ticker else "#2E86C1" for t in df.index]
    for ax, metric in zip(axes, metrics):
        ax.bar(df.index, df[metric], color=colors)
        ax.axhline(comps_result["peer_median"][metric], color="black", linestyle="--", linewidth=1, label="Peer median")
        ax.set_title(metric)
        ax.legend(fontsize=8)
    fig.suptitle(f"{target_ticker} vs peers (red = {target_ticker})")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "comps_multiples_chart.png", dpi=150)
    plt.close(fig)
 
 
def plot_fcf_projection(dcf_result, target_ticker):
    fig, ax = plt.subplots(figsize=(8, 5))
    years = [f"Yr {y}" for y in dcf_result["years"]]
    ax.bar(years, dcf_result["projected_fcf"], color="#2E86C1", label="Projected FCF")
    ax2 = ax.twinx()
    ax2.plot(years, [g * 100 for g in dcf_result["growth_path"]], color="#C0392B", marker="o", label="Growth rate")
    ax.set_ylabel("Projected FCF ($M)")
    ax2.set_ylabel("Revenue growth (%)")
    ax.set_title(f"{target_ticker}: 5yr FCF projection")
    fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.88))
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fcf_projection_chart.png", dpi=150)
    plt.close(fig)
 
 
# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
 
def main():
    print(f"Equity valuation: {TARGET_TICKER} (as of {AS_OF_DATE})\n")
 
    print("[1/5] fetching data...")
    target_data, _ = get_company_data(TARGET_TICKER)
    peers_data = {p: get_company_data(p)[0] for p in PEER_TICKERS}
    risk_free_rate = get_risk_free_rate()
 
    print("\n[2/5] WACC...")
    wacc_components = compute_wacc(target_data, risk_free_rate)
    print(f"  rf: {risk_free_rate:.2%}  beta: {target_data['beta']:.2f}  "
          f"Ke: {wacc_components['cost_of_equity']:.2%}  Kd(at): {wacc_components['cost_of_debt_aftertax']:.2%}")
    print(f"  weights: {wacc_components['weight_equity']:.1%} equity / {wacc_components['weight_debt']:.1%} debt")
    print(f"  WACC: {wacc_components['wacc']:.2%}")
 
    print("\n[3/5] DCF...")
    dcf_result = run_dcf(target_data, wacc=wacc_components["wacc"], terminal_growth_rate=TERMINAL_GROWTH_RATE)
 
    print("\n[4/5] comps...")
    comps_result = run_comps(TARGET_TICKER, target_data, peers_data)
    print(comps_result["table"].to_string())
    for m, prem in comps_result["premium_vs_median"].items():
        tag = "premium" if prem > 0 else "discount"
        print(f"  {TARGET_TICKER}: {abs(prem):.0%} {tag} to peer median on {m}")
 
    print("\n[5/5] sensitivity + charts...")
    sensitivity_grid = run_sensitivity(target_data, wacc_components["wacc"],
                                        WACC_SENSITIVITY_RANGE, TERMINAL_GROWTH_SENSITIVITY_VALUES)
    print(sensitivity_grid.round(0).to_string())
    plot_sensitivity_heatmap(sensitivity_grid, TARGET_TICKER, dcf_result["current_price"])
    plot_comps_chart(comps_result, TARGET_TICKER)
    plot_fcf_projection(dcf_result, TARGET_TICKER)
 
    sensitivity_grid.to_csv(RESULTS_DIR / "sensitivity_table.csv")
    comps_result["table"].to_csv(RESULTS_DIR / "comps_table.csv")
 
    print("\ndone - charts/CSVs in ./results/")
 
    return {
        "target_data": target_data, "wacc_components": wacc_components,
        "dcf_result": dcf_result, "comps_result": comps_result,
        "sensitivity_grid": sensitivity_grid,
    }
 
 
if __name__ == "__main__":
    main()