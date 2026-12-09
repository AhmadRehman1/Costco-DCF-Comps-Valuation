"""Monte Carlo: draw the judgement-call inputs from ranges instead of picking
three scenarios by hand, and report the value distribution plus which inputs
the answer is most sensitive to.

Ranges are uniform - there's no data to justify anything fancier, and uniform
draws make it obvious the ranges themselves are the assumption."""

from dataclasses import replace

import numpy as np
import pandas as pd

from .config import MC_DRAWS, MC_SEED
from .dcf import BASE

# (low, high) for each input. beta spans bottom-up -> Blume-adjusted, filled in at run time
RANGES = {
    "erp": (0.040, 0.055),
    "terminal_growth": (0.015, 0.030),
    "terminal_ronic": (0.10, 0.25),
    "fade_years": (5, 15),              # integer
    "trend_capture": (0.0, 1.0),
    "comp_long_run": (0.03, 0.05),
    "net_openings": (22, 32),
    "renewal_rate": (0.880, 0.910),
    "fee_hike_pct": (0.04, 0.10),
}


def draw_inputs(n, beta_range, seed=MC_SEED):
    rng = np.random.default_rng(seed)
    draws = {"beta": rng.uniform(*beta_range, n)}
    for k, (lo, hi) in RANGES.items():
        draws[k] = rng.integers(lo, hi + 1, n) if k == "fade_years" else rng.uniform(lo, hi, n)
    return pd.DataFrame(draws)


def run_monte_carlo(model, beta_range, n=MC_DRAWS, seed=MC_SEED):
    inputs = draw_inputs(n, beta_range, seed)
    prices = np.empty(n)
    for i, row in enumerate(inputs.itertuples(index=False)):
        a = replace(BASE, ronic=row.terminal_ronic, fade_years=int(row.fade_years), trend_capture=row.trend_capture,
                    comp_long_run=row.comp_long_run, net_openings=row.net_openings, renewal_rate=row.renewal_rate,
                    fee_hike_pct=row.fee_hike_pct)
        prices[i] = model.price(a, beta=row.beta, erp=row.erp, g=row.terminal_growth)
    out = inputs.copy()
    out["implied_price"] = prices
    return out


def summarise(mc, market_price):
    p = mc["implied_price"]
    pct = p.quantile([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    summary = {"draws": len(p), "mean": p.mean(), **{f"p{int(q * 100)}": v for q, v in pct.items()},
               "prob_above_market": float((p >= market_price).mean()), "max": p.max()}
    # Spearman rank correlation with the output - robust to the non-linear TV maths
    ranks = mc.rank()
    drivers = (ranks.drop(columns="implied_price").corrwith(ranks["implied_price"])
               .rename("rank_corr").to_frame())
    drivers["abs"] = drivers["rank_corr"].abs()
    return summary, drivers.sort_values("abs", ascending=False).drop(columns="abs")
