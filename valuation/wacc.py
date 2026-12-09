"""Cost of capital. WACC = E/V * Ke + D/V * Kd * (1 - t), market-value weights
(WACC is the cost of raising capital today, so book weights would be wrong)."""

import pandas as pd

from .config import AA_CREDIT_SPREAD, EQUITY_RISK_PREMIUM, TAX_RATE


def cost_of_equity(beta, risk_free_rate, erp=EQUITY_RISK_PREMIUM):
    """CAPM: Ke = Rf + beta * ERP"""
    return risk_free_rate + beta * erp


def cost_of_debt_aftertax(risk_free_rate, spread=AA_CREDIT_SPREAD, tax_rate=TAX_RATE):
    """pre-tax Kd = Rf + credit spread, then tax-affected since interest is deductible"""
    return (risk_free_rate + spread) * (1 - tax_rate)


def wacc(market_cap, debt, beta, risk_free_rate, erp=EQUITY_RISK_PREMIUM):
    ke = cost_of_equity(beta, risk_free_rate, erp)
    kd = cost_of_debt_aftertax(risk_free_rate)
    w_e = market_cap / (market_cap + debt)
    w_d = 1 - w_e
    return {"beta": beta, "erp": erp, "cost_of_equity": ke, "cost_of_debt_pretax": risk_free_rate + AA_CREDIT_SPREAD,
            "cost_of_debt_aftertax": kd, "weight_equity": w_e, "weight_debt": w_d, "debt": debt,
            "wacc": w_e * ke + w_d * kd}


def implied_beta_from_wacc(target_wacc, w, risk_free_rate, erp=EQUITY_RISK_PREMIUM):
    """invert the WACC formula for beta, holding the capital structure fixed"""
    ke = (target_wacc - w["weight_debt"] * w["cost_of_debt_aftertax"]) / w["weight_equity"]
    return (ke - risk_free_rate) / erp


def blume_adjust(raw_beta):
    """Blume (1975): betas regress toward 1 over time -> 2/3 raw + 1/3 market"""
    return 0.67 * raw_beta + 0.33


def unlever(beta, de, tax_rate=TAX_RATE):
    return beta / (1 + (1 - tax_rate) * de)


def relever(beta_u, de, tax_rate=TAX_RATE):
    return beta_u * (1 + (1 - tax_rate) * de)


def bottom_up_beta(peers, target, peer_betas=None, tax_rate=TAX_RATE):
    """Unlever each peer's beta (Hamada), take the median, relever at COST's D/E.
    net debt (EV - market cap, floored at 0) is D for everyone, so the unlever and
    relever steps use one definition. median because single-name betas are noisy."""
    rows = []
    for t, d in peers.items():
        b = (peer_betas or {}).get(t, d["beta"])
        de = max((d.get("enterprise_value") or d["market_cap"]) - d["market_cap"], 0) / d["market_cap"]
        rows.append({"Ticker": t, "levered_beta": b, "net_debt_to_equity": de, "unlevered_beta": unlever(b, de)})
    df = pd.DataFrame(rows).set_index("Ticker")
    t_de = max((target.get("enterprise_value") or target["market_cap"]) - target["market_cap"], 0) / target["market_cap"]
    return relever(df["unlevered_beta"].median(), t_de), df
