import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import RESULTS_DIR, TAX_RATE

RED, BLUE, GREY, GREEN, ORANGE = "#C0392B", "#2E86C1", "#7F8C8D", "#27AE60", "#E67E22"


def _save(fig, name):
    RESULTS_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / name, dpi=150)
    plt.close(fig)


def _market_line(ax, price, vertical=False, extra=""):
    (ax.axvline if vertical else ax.axhline)(price, color="black", linestyle="--", linewidth=1,
                                             label=f"Market ${price:,.0f}{extra}")


def heatmap(grid, title, name, price):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(grid.astype(float), annot=True, fmt=".0f", cmap="RdYlGn", center=price,
                cbar_kws={"label": "Implied share price ($)"}, linewidths=0.5, ax=ax)
    ax.set_title(title)
    _save(fig, name)


def comps_chart(comps, target):
    df = comps["table"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    colors = [RED if t == target else BLUE for t in df.index]
    for ax, m in zip(axes, ["P/E", "EV/EBITDA", "P/S"]):
        ax.bar(df.index, df[m], color=colors)
        ax.axhline(comps["peer_median"][m], color="black", linestyle="--", linewidth=1, label="Peer median")
        ax.set_title(m)
        ax.legend(fontsize=8)
    fig.suptitle(f"{target} vs retail peers (red = {target})")
    _save(fig, "comps_multiples_chart.png")


def stage1_chart(r, target):
    s1 = r["stage1"]
    years = [f"Yr {y}" for y in s1["year"]]
    m_nopat, f_nopat = s1["merch_ebit"] * (1 - TAX_RATE), s1["membership_ebit"] * (1 - TAX_RATE)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(years, m_nopat, color=BLUE, label="Merchandise NOPAT")
    ax.bar(years, f_nopat, bottom=m_nopat, color=GREEN, label="Membership NOPAT")
    ax.plot(years, s1["fcff"], color=RED, marker="o", linewidth=2, label="FCFF")
    ax.set_ylabel("$M")
    ax.set_title(f"{target}: stage 1 NOPAT by segment and FCFF (base case)")
    ax.legend(loc="upper left")
    _save(fig, "fcf_projection_chart.png")


def three_stage_chart(frame, r, target):
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = [BLUE if s == 1 else ORANGE for s in frame["stage"]]
    ax.bar(frame.index, frame["fcff"], color=colors)
    ax2 = ax.twinx()
    ax2.plot(frame.index, frame["nopat_growth"] * 100, color=RED, marker=".", label="NOPAT growth (%)")
    ax2.set_ylabel("NOPAT growth (%)")
    ax.set_xlabel("Year")
    ax.set_ylabel("FCFF ($M)")
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend([Patch(color=BLUE), Patch(color=ORANGE)] + h2, ["Stage 1: explicit", "Stage 2: fade"] + l2,
              loc="upper left")
    ax.set_title(f"{target}: three-stage FCFF (TV = {r['tv_share_of_ev']:.0%} of EV, "
                 f"exit {r['implied_exit_ev_ebitda']:.1f}x EBITDA)")
    _save(fig, "three_stage_fcff.png")


def segment_history(hist, target):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = hist.index.astype(str)
    for col, color, label, fmt in [("fee_share_of_revenue", GREY, "Membership fees % of revenue", "{:.1f}%"),
                                   ("fee_share_of_ebit", GREEN, "Membership fees % of operating income", "{:.0f}%")]:
        ax.plot(x, hist[col] * 100, marker="o", color=color, label=label)
        for xi, v in zip(x, hist[col] * 100):
            ax.annotate(fmt.format(v), (xi, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_ylim(0, 70)
    ax.set_ylabel("%")
    ax.set_xlabel("Fiscal year")
    ax.set_title(f"{target}: ~2% of revenue, ~half of operating income")
    ax.legend(loc="center right")
    _save(fig, "segment_mix_history.png")


def bridge_chart(bridge, price, target):
    labels = list(bridge.index) + ["v3 base case"]
    prices = np.append(bridge["Implied price"].values, bridge["Implied price"].iloc[-1])
    v2_end = list(bridge.index).index("+ value-driver terminal value")
    fig, ax = plt.subplots(figsize=(15, 6))
    for i, p in enumerate(prices):
        if i in (0, len(prices) - 1):
            ax.bar(i, p, color=BLUE)
            txt, top = f"${p:,.0f}", p
        else:
            d = p - prices[i - 1]
            ax.bar(i, abs(d), bottom=min(p, prices[i - 1]), color=GREEN if d >= 0 else RED)
            txt, top = f"{d:+,.0f}", max(p, prices[i - 1])
        ax.text(i, top + 12, txt, ha="center", fontsize=9)
    ax.axvline(v2_end + 0.5, color=GREY, linewidth=1, linestyle=":")
    ax.text(v2_end + 0.4, price * 0.93, f"v2 = ${prices[v2_end]:,.0f}", ha="right", color=GREY, fontsize=9)
    _market_line(ax, price)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([textwrap.fill(l, 17) for l in labels], fontsize=8)
    ax.set_ylabel("Implied share price ($)")
    ax.set_title(f"{target}: what each modelling change is worth (v1 -> v2 -> v3)")
    ax.legend(loc="upper left")
    _save(fig, "valuation_bridge.png")


def scenario_chart(scen, v1, v2, price, target):
    fig, ax = plt.subplots(figsize=(9, 5))
    names = ["v1", "v2"] + [f"v3 {s}" for s in scen.index]
    vals = [v1, v2] + list(scen["Implied price"])
    ax.bar(names, vals, color=[GREY, GREY, RED, BLUE, GREEN])
    for i, v in enumerate(vals):
        ax.text(i, v + 12, f"${v:,.0f}", ha="center")
    _market_line(ax, price)
    ax.set_ylabel("Implied share price ($)")
    ax.set_title(f"{target}: scenario values vs market")
    ax.legend()
    _save(fig, "scenario_chart.png")


def beta_chart(beta_df, price, implied_beta, target):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels = [f"{i}\n(beta {b:.2f})" for i, b in zip(beta_df.index, beta_df["Beta"])]
    ax.barh(labels, beta_df["Implied price"], color=BLUE)
    for i, v in enumerate(beta_df["Implied price"]):
        ax.text(v + 8, i, f"${v:,.0f}", va="center", fontsize=9)
    _market_line(ax, price, vertical=True,
                 extra=f" (implied beta {implied_beta:.2f})" if implied_beta is not None else "")
    ax.set_xlabel("Base-case implied share price ($)")
    ax.set_title(f"{target}: implied value across beta estimates")
    ax.legend(loc="lower right")
    _save(fig, "beta_panel.png")


def cap_chart(curves, price, cap_table, target):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for (label, s), color in zip(curves.items(), [GREY, BLUE, ORANGE, RED]):
        yrs = cap_table.loc[label, "hold_years"]
        tag = f"{yrs:.0f} yrs" if yrs is not None and yrs == yrs else "never"
        ax.plot(s.index, s.values, color=color, linewidth=2, label=f"{label} growth held: {tag}")
        if yrs is not None and yrs == yrs and yrs <= s.index.max():
            ax.plot(yrs, price, marker="o", color=color)
    _market_line(ax, price)
    ax.set_ylim(top=max(price * 1.6, ax.get_ylim()[0] + 1))
    ax.set_xlabel("Years the growth rate is held after yr5 (at stage-1 ROIIC), then a 10-yr fade")
    ax.set_ylabel("Implied share price ($)")
    ax.set_title(f"{target}: how long must high growth last to justify the price?")
    ax.legend(loc="upper left")
    _save(fig, "implied_duration_curve.png")


def mc_hist(mc, summary, price, target):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(mc["implied_price"], bins=60, color=BLUE, alpha=0.85)
    for k, ls in [("p10", ":"), ("p50", "-"), ("p90", ":")]:
        ax.axvline(summary[k], color=GREY, linestyle=ls, linewidth=1.2)
        ax.text(summary[k], ax.get_ylim()[1] * 0.92, f"{k.upper()}\n${summary[k]:,.0f}", ha="center", fontsize=8,
                color=GREY, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    _market_line(ax, price, vertical=True, extra=f" (P = {summary['prob_above_market']:.1%})")
    ax.set_xlabel("Implied share price ($)")
    ax.set_ylabel("Draws")
    ax.set_title(f"{target}: Monte Carlo, {summary['draws']:,} draws")
    ax.legend(loc="upper right")
    _save(fig, "monte_carlo_distribution.png")


def mc_drivers(drivers, target):
    names = {"beta": "Beta", "erp": "Equity risk premium", "trend_capture": "Merch margin trend captured",
             "terminal_growth": "Terminal growth", "fade_years": "Fade length (yrs)", "comp_long_run": "Long-run comps",
             "terminal_ronic": "Terminal RONIC", "renewal_rate": "Renewal rate", "fee_hike_pct": "Next fee hike size",
             "net_openings": "Net openings / yr"}
    d = drivers.iloc[::-1].rename(index=names)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(d.index, d["rank_corr"], color=[GREEN if v > 0 else RED for v in d["rank_corr"]])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Rank correlation with implied price")
    ax.set_title(f"{target}: what drives the Monte Carlo value")
    _save(fig, "monte_carlo_drivers.png")


def football_field(rows, price, target):
    """rows: list of (label, low, high, point or None)"""
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(rows) + 1.8))
    for i, (label, lo, hi, pt) in enumerate(rows[::-1]):
        ax.barh(i, hi - lo, left=lo, color=BLUE, alpha=0.75, height=0.55)
        ax.text(lo - 8, i, f"${lo:,.0f}", va="center", ha="right", fontsize=8)
        ax.text(hi + 8, i, f"${hi:,.0f}", va="center", ha="left", fontsize=8)
        if pt is not None:
            ax.plot(pt, i, marker="|", color="black", markersize=16)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9)
    ax.set_xlim(min(r[1] for r in rows) - 90, max(max(r[2] for r in rows), price) + 90)
    _market_line(ax, price, vertical=True)
    ax.set_xlabel("Implied share price ($)")
    ax.set_title(f"{target}: valuation football field (| = central estimate)")
    ax.legend(loc="lower right")
    _save(fig, "football_field.png")


def pe_history_chart(hist, stats, target):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hist.index, hist["pe"], color=BLUE, linewidth=1.8, label="P/E (TTM diluted EPS known at the time)")
    ax.axhline(stats["median"], color=GREY, linestyle="--", linewidth=1, label=f"10y median {stats['median']:.1f}x")
    ax.axhspan(stats["p25"], stats["p75"], color=GREY, alpha=0.15, label="10y interquartile range")
    ax.scatter([hist.index[-1]], [stats["current"]], color=RED, zorder=3,
               label=f"as of: {stats['current']:.1f}x ({stats['current_percentile']:.0%} percentile)")
    ax.set_ylabel("P/E")
    ax.set_title(f"{target}: trailing P/E over the last decade")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, "pe_history.png")


def regression_chart(pit, reg, target):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = {"Target": RED, "Retail peer": BLUE, "Compounder": GREEN}
    for grp, sub in pit.groupby("Group"):
        ax.scatter(sub["Revenue growth"] * 100, sub["P/E"], color=colors[grp], s=60, label=grp, zorder=3)
        for t, r in sub.iterrows():
            ax.annotate(t, (r["Revenue growth"] * 100, r["P/E"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    xs = np.linspace(pit["Revenue growth"].min(), pit["Revenue growth"].max(), 50)
    ax.plot(xs * 100, reg["intercept"] + reg["slope"] * xs, color=GREY, linestyle="--",
            label=f"peer fit (R² = {reg['r2']:.2f})")
    ax.set_xlabel("TTM revenue growth (%)")
    ax.set_ylabel("P/E (TTM)")
    ax.set_title(f"{target}: does growth explain the P/E premium? (fitted {reg['cost_fitted_pe']:.0f}x "
                 f"vs actual {reg['cost_actual_pe']:.0f}x)")
    ax.legend(fontsize=8)
    _save(fig, "pe_vs_growth.png")
