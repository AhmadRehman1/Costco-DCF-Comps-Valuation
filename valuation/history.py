"""Historical analysis: turns raw 10-K lines into the ratios the forecast runs on."""

import numpy as np
import pandas as pd

from .config import (COMP_LONG_RUN, COMP_START, MEMBERSHIP_FEE_CONTRIBUTION, OP_LEASE_RATE,
                     RENEWAL_RATE, TAX_RATE)

SERIES = ["net_sales", "membership_fees", "operating_income", "d_and_a", "capex", "ocf", "sbc",
          "current_assets", "cash", "short_term_inv", "current_liabilities", "current_debt",
          "ppe_net", "op_lease_rou", "paid_members", "warehouses"]


def build_history(f, tax_rate=TAX_RATE):
    years = sorted(f["net_sales"])
    h = pd.DataFrame(index=pd.Index(years, name="FY"))
    for k in SERIES:
        h[k] = pd.Series(f[k])
    h["executive_members"] = pd.Series(f.get("executive_members", {}))
    h["unusual_items"] = pd.Series(f.get("unusual_items", {})).reindex(years).fillna(0)
    h["comp_sales_ex_gas_fx"] = pd.Series(f.get("comp_sales_ex_gas_fx", {}))

    h["revenue"] = h["net_sales"] + h["membership_fees"]
    h["ebit_normalised"] = h["operating_income"] + h["unusual_items"]
    h["ebit_margin_norm"] = h["ebit_normalised"] / h["revenue"]
    # merchandise EBIT = total EBIT less the membership fee contribution
    h["merch_ebit_norm"] = h["ebit_normalised"] - h["membership_fees"] * MEMBERSHIP_FEE_CONTRIBUTION
    h["merch_margin_norm"] = h["merch_ebit_norm"] / h["net_sales"]
    h["fee_share_of_revenue"] = h["membership_fees"] / h["revenue"]
    h["fee_share_of_ebit"] = h["membership_fees"] * MEMBERSHIP_FEE_CONTRIBUTION / h["ebit_normalised"]

    # operating NWC: current assets ex cash/investments less current liabilities ex
    # debt. Costco's is negative (suppliers paid after goods are sold, members
    # prepay fees), so growth *releases* cash
    h["nwc"] = ((h["current_assets"] - h["cash"] - h["short_term_inv"])
                - (h["current_liabilities"] - h["current_debt"]))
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

    # warehouse economics
    h["net_openings"] = h["warehouses"].diff()
    h["unit_growth"] = h["warehouses"].pct_change()
    h["net_sales_growth"] = h["net_sales"].pct_change()
    h["sales_per_warehouse"] = h["net_sales"] / h["warehouses"].rolling(2).mean()
    h["growth_capex_per_opening"] = (h["capex"] - h["d_and_a"]) / h["net_openings"]
    return h


def derive_drivers(hist, f):
    """Base-year (TTM to the latest 10-Q) levels and historical ratios."""
    last = hist.index.max()
    last3 = hist.index[-3:]
    first3 = hist.index[-4]
    n = last - first3
    ttm = {k: f[k][last] + f["ytd_current"][k] - f["ytd_prior"][k]
           for k in ["net_sales", "membership_fees", "operating_income"]}
    ttm_revenue = ttm["net_sales"] + ttm["membership_fees"]

    members_now, members_ago = f["paid_members_latest"], f["paid_members_year_ago"]
    slope = np.polyfit(hist.index.values.astype(float), hist["merch_margin_norm"].values, 1)[0]
    lease_rate = f.get("op_lease_rate", OP_LEASE_RATE)

    return {
        "ttm_revenue": ttm_revenue,
        "ttm_net_sales": ttm["net_sales"],
        "ttm_membership_fees": ttm["membership_fees"],
        "ttm_ebit": ttm["operating_income"],
        "ttm_merch_margin": (ttm["operating_income"] - ttm["membership_fees"] * MEMBERSHIP_FEE_CONTRIBUTION)
                            / ttm["net_sales"],
        "net_sales_growth_latest": f["ytd_current"]["net_sales"] / f["ytd_prior"]["net_sales"] - 1,
        "net_sales_cagr_3y": (hist.loc[last, "net_sales"] / hist.loc[first3, "net_sales"]) ** (1 / n) - 1,
        "revenue_cagr_3y": (hist.loc[last, "revenue"] / hist.loc[first3, "revenue"]) ** (1 / n) - 1,
        "merch_margin_3y_avg": hist.loc[last3, "merch_margin_norm"].mean(),
        "merch_margin_slope": slope,
        "ebit_margin_3y_avg": hist.loc[last3, "ebit_margin_norm"].mean(),
        "da_pct": hist.loc[last3, "da_pct"].mean(),
        "capex_pct": hist.loc[last, "capex_pct"],
        "nwc_pct": hist.loc[last3, "nwc_pct"].mean(),
        "members_base": members_now,
        # gross sign-ups over the last 12m implied by the renewal rate
        "gross_adds_base": members_now - members_ago * RENEWAL_RATE,
        # latest-quarter annualised fees / period-end members, so the tail of the
        # Sep 2024 fee hike is in the base rather than understated by TTM
        "fee_per_member_base": f["q_latest"]["membership_fees"] * 52 / f["q_latest"]["weeks"] / members_now,
        "fee_per_member_ttm": ttm["membership_fees"] / ((members_now + members_ago) / 2),
        "warehouses_base": f["warehouses_latest"],
        "capex_per_opening_base": hist.loc[last3, "growth_capex_per_opening"].mean(),
        "comp_start": COMP_START,
        "comp_long_run": COMP_LONG_RUN,
        "roic_latest": hist.loc[last, "roic"],
        # equity bridge, from the filings
        "long_term_debt": f["long_term_debt_total"],
        "finance_leases": f["finance_lease_liabilities"],
        "operating_leases": f["operating_lease_liabilities"],
        "lease_rate": lease_rate,
        # implied interest inside operating lease rent, as a share of revenue
        "lease_addback_pct": f["operating_lease_liabilities"] * lease_rate / ttm_revenue,
        "unvested_rsus_m": f["unvested_rsus_m"],
    }
