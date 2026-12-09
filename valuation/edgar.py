"""SEC EDGAR pulls, point-in-time.

Every XBRL fact carries the date it was filed, so filtering on filed <= as_of
reproduces what an analyst could actually have seen on that date - later
restatements and the FY2026 10-K (filed after AS_OF_DATE) are excluded.

Raw downloads go to data/raw/ (git-ignored); derived numbers go to data/cache/.
"""

import html
import json
import re
import time
import urllib.request
from datetime import date, timedelta

from .config import ROOT, SEC_USER_AGENT

RAW_DIR = ROOT / "data" / "raw"
DURATION_FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT")


# ---------------------------------------------------------------------------
# HTTP + caching
# ---------------------------------------------------------------------------

def _get(url, cache_name, max_age_days=None):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / cache_name
    if path.exists() and (max_age_days is None or time.time() - path.stat().st_mtime < max_age_days * 86400):
        return path.read_bytes()
    req = urllib.request.Request(url, headers={"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "identity"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read()
            path.write_bytes(body)
            time.sleep(0.15)   # stay well under SEC's 10 requests/second
            return body
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def companyfacts(cik):
    # facts are point-in-time filtered by 'filed', so a fresh copy is always safe to use
    body = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                f"companyfacts_{cik}.json", max_age_days=30)
    return json.loads(body)


def submissions(cik):
    body = _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", f"submissions_{cik}.json",
                max_age_days=30)
    s = json.loads(body)["filings"]["recent"]
    return [dict(form=f, filed=d, accn=a, doc=p, period=r)
            for f, d, a, p, r in zip(s["form"], s["filingDate"], s["accessionNumber"],
                                     s["primaryDocument"], s["reportDate"])]


def filing_text(cik, filing):
    accn = filing["accn"].replace("-", "")
    body = _get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/{filing['doc']}",
                f"{cik}_{accn}_{filing['doc']}")
    t = body.decode("utf-8", errors="ignore")
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ")
    return re.sub(r"\s+", " ", t)


def latest_filings(cik, form, as_of, n=1):
    return sorted([f for f in submissions(cik) if f["form"] == form and f["filed"] <= as_of],
                  key=lambda f: f["filed"], reverse=True)[:n]


# ---------------------------------------------------------------------------
# XBRL fact helpers
# ---------------------------------------------------------------------------

def _d(s):
    return date.fromisoformat(s)


def _days(start, end):
    return (_d(end) - _d(start)).days


def _rows(cf, tag):
    for ns in ("us-gaap", "dei"):
        t = cf["facts"].get(ns, {}).get(tag)
        if t:
            units = t["units"]
            for u in ("USD", "USD/shares", "shares", "pure"):
                if u in units:
                    return units[u]
            return next(iter(units.values()))
    return []


def _point_in_time(rows, as_of, duration):
    """{(start, end): value} using, for each period, the latest value filed on/before as_of."""
    out = {}
    for r in sorted(rows, key=lambda r: r["filed"]):
        if r["filed"] > as_of or r.get("form") not in DURATION_FORMS:
            continue
        if duration != bool(r.get("start")):
            continue
        out[(r.get("start"), r["end"])] = r["val"]
    return out


def annual_series(cf, tags, as_of, years=None, scale=1e6):
    """fiscal-year values from 10-K-length periods (>=350 days), keyed by the
    calendar year the fiscal year ends in. tags are tried in order and merged,
    which handles companies switching tags (e.g. Revenues -> RevenueFromContract...)."""
    out = {}
    for tag in tags:
        vals = _point_in_time(_rows(cf, tag), as_of, duration=True)
        for (s, e), v in vals.items():
            if 350 <= _days(s, e) <= 380:
                out.setdefault(_d(e).year, v / scale)
    if years is not None:
        out = {y: out[y] for y in years if y in out}
    return dict(sorted(out.items()))


def annual_instant(cf, tags, as_of, fy_ends, scale=1e6):
    """balance-sheet values at given fiscal year-end dates {year: 'YYYY-MM-DD'}."""
    out = {}
    for tag in tags:
        vals = _point_in_time(_rows(cf, tag), as_of, duration=False)
        for y, end in fy_ends.items():
            if y not in out and (None, end) in vals:
                out[y] = vals[(None, end)] / scale
    return dict(sorted(out.items()))


def latest_instant(cf, tags, as_of, scale=1e6):
    best = None
    for tag in tags:
        vals = _point_in_time(_rows(cf, tag), as_of, duration=False)
        if vals:
            (_, end), v = max(vals.items(), key=lambda kv: kv[0][1])
            if best is None or end > best[0]:
                best = (end, v / scale)
    return best   # (end_date, value) or None


def ttm(cf, tags, as_of, scale=1e6):
    """trailing-twelve-month value as of a date: the latest 10-K year, or
    FY + YTD - prior-year YTD when the latest filing is a 10-Q.
    returns (value, period_end) or None."""
    best = None
    for tag in tags:
        vals = _point_in_time(_rows(cf, tag), as_of, duration=True)
        if vals:
            end = max(e for _, e in vals)
            if best is None or end > best[0]:
                best = (end, vals)
    if best is None:
        return None
    end, vals = best
    (s, e), v = max(((k, v) for k, v in vals.items() if k[1] == end), key=lambda kv: _days(*kv[0]))
    d = _days(s, e)
    if d >= 350:
        return v / scale, e
    prior = [(abs((_d(e) - _d(k[1])).days - 364), v2) for k, v2 in vals.items()
             if abs(_days(*k) - d) <= 8 and abs((_d(e) - _d(k[1])).days - 364) <= 10]
    fy = [(abs((_d(s) - _d(k[1])).days - 1), v2) for k, v2 in vals.items()
          if _days(*k) >= 350 and abs((_d(s) - _d(k[1])).days - 1) <= 8]
    if not prior or not fy:
        return None
    return (min(fy)[1] + v - min(prior)[1]) / scale, e


# ---------------------------------------------------------------------------
# Costco operating fundamentals (XBRL + filing text)
# ---------------------------------------------------------------------------

def _num(s):
    return float(s.replace(",", ""))


def _search(pattern, text, what):
    m = re.search(pattern, text)
    if not m:
        raise ValueError(f"couldn't find {what} in filing text")
    return [_num(g) for g in m.groups()]


def pull_cost_fundamentals(cik, as_of, n_years=5):
    """Rebuilds data.SEC_FUNDAMENTALS from EDGAR. Items Costco reports in XBRL come
    from companyfacts; items that are dimensioned or only in the text (membership
    fees, members, warehouses, the 10-Q year-to-date columns) are parsed from the
    filing documents themselves."""
    cf = companyfacts(cik)
    tenks = latest_filings(cik, "10-K", as_of, n=3)          # each covers 3 fiscal years
    tenq = latest_filings(cik, "10-Q", as_of, n=1)[0]
    last_fy = _d(tenks[0]["period"]).year
    years = list(range(last_fy - n_years + 1, last_fy + 1))

    # fiscal year-end dates, for balance sheet items
    rev_tags = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"]
    fy_ends = {}
    for (s, e) in _point_in_time(_rows(cf, rev_tags[1]), as_of, True):
        if 350 <= _days(s, e) <= 380:
            fy_ends[_d(e).year] = e
    fy_ends = {y: fy_ends[y] for y in years if y in fy_ends}

    f = {}
    revenue = annual_series(cf, rev_tags, as_of, years)
    f["operating_income"] = annual_series(cf, ["OperatingIncomeLoss"], as_of, years)
    f["d_and_a"] = annual_series(cf, ["DepreciationDepletionAndAmortization"], as_of, years)
    f["capex"] = annual_series(cf, ["PaymentsToAcquirePropertyPlantAndEquipment"], as_of, years)
    f["ocf"] = annual_series(cf, ["NetCashProvidedByUsedInOperatingActivities"], as_of, years)
    f["sbc"] = annual_series(cf, ["ShareBasedCompensation"], as_of, years)
    for key, tags in [("current_assets", ["AssetsCurrent"]),
                      ("cash", ["CashAndCashEquivalentsAtCarryingValue"]),
                      ("short_term_inv", ["ShortTermInvestments"]),
                      ("current_liabilities", ["LiabilitiesCurrent"]),
                      ("current_debt", ["LongTermDebtCurrent"]),
                      ("ppe_net", ["PropertyPlantAndEquipmentNet"]),
                      ("op_lease_rou", ["OperatingLeaseRightOfUseAsset"])]:
        f[key] = annual_instant(cf, tags, as_of, fy_ends)

    # --- 10-K text: three fiscal years per filing, newest first --------------
    fees, members, execs, whs = {}, {}, {}, {}
    for k in tenks:
        t = filing_text(cik, k)
        y0 = _d(k["period"]).year
        yrs = [y0, y0 - 1, y0 - 2]
        for store, pat, what in [
            (fees, r"Membership fees \$ ?([\d,]+) \$ ?([\d,]+) \$ ?([\d,]+)", "membership fees"),
            (members, r"Total paid members (?:\d )?([\d,]+) ([\d,]+) ([\d,]+)", "paid members"),
            (whs, r"Costco operated (\d[\d,]*), (\d[\d,]*),? and (\d[\d,]*) warehouses worldwide", "warehouses"),
        ]:
            for y, v in zip(yrs, _search(pat, t, what)):
                store.setdefault(y, v)
        m = re.search(r"Executive members represented (\d[\d,]*), (\d[\d,]*),? and (\d[\d,]*)", t)
        if m:
            for y, v in zip(yrs, [_num(g) for g in m.groups()]):
                execs.setdefault(y, v / 1000)
        if k is tenks[0]:
            ren = _search(r"renewal rate was ([\d.]+)% in the U\.S\. and Canada and ([\d.]+)% worldwide",
                          t, "renewal rate")
            f["renewal_rate_us_canada"], f["renewal_rate_worldwide"] = ren[0] / 100, ren[1] / 100

    f["membership_fees"] = {y: fees[y] for y in years if y in fees}
    f["net_sales"] = {y: revenue[y] - fees[y] for y in years if y in revenue and y in fees}
    f["paid_members"] = {y: members[y] / 1000 for y in years if y in members}
    f["executive_members"] = {y: execs[y] for y in years if y in execs}
    f["warehouses"] = {y: whs[y] for y in years if y in whs}

    # --- latest 10-Q text: quarter + year-to-date columns --------------------
    t = filing_text(cik, tenq)
    q_ns = _search(r"Net sales \$ ?([\d,]+) \$ ?([\d,]+) \$ ?([\d,]+) \$ ?([\d,]+)", t, "10-Q net sales")
    q_mf = _search(r"Membership fees \$? ?([\d,]+) \$? ?([\d,]+) \$? ?([\d,]+) \$? ?([\d,]+)", t, "10-Q fees")
    q_oi = _search(r"Operating income \$? ?([\d,]+) \$? ?([\d,]+) \$? ?([\d,]+) \$? ?([\d,]+)", t, "10-Q EBIT")
    weeks = int(_search(r"(\d+) Weeks Ended", t, "quarter length")[0])
    f["ytd_current"] = {"net_sales": q_ns[2], "membership_fees": q_mf[2], "operating_income": q_oi[2]}
    f["ytd_prior"] = {"net_sales": q_ns[3], "membership_fees": q_mf[3], "operating_income": q_oi[3]}
    f["q_latest"] = {"membership_fees": q_mf[0], "weeks": weeks}
    pm = _search(r"paid members \(000s\) ([\d,]+) ([\d,]+)", t, "10-Q paid members")
    f["paid_members_latest"], f["paid_members_year_ago"] = pm[0] / 1000, pm[1] / 1000
    f["warehouses_latest"] = _search(r"Costco operated (\d[\d,]*) warehouses worldwide", t, "10-Q warehouses")[0]
    rsus = [_num(x) for x in re.findall(r"([\d,]+) (?:time-based|performance-based) RSUs", t)]
    f["unvested_rsus_m"] = sum(rsus) / 1e6 if rsus else None

    # --- balance sheet for the equity bridge -------------------------------------
    ltd = latest_instant(cf, ["DebtInstrumentCarryingAmount", "LongTermDebt"], as_of)
    fin = latest_instant(cf, ["FinanceLeaseLiability"], as_of)
    opl = latest_instant(cf, ["OperatingLeaseLiability"], as_of)
    f["long_term_debt_total"] = ltd[1] if ltd else None
    f["finance_lease_liabilities"] = fin[1] if fin else None
    f["operating_lease_liabilities"] = opl[1] if opl else None
    rate = latest_instant(cf, ["OperatingLeaseWeightedAverageDiscountRatePercent"], as_of, scale=1)
    f["op_lease_rate"] = rate[1] if rate else None

    f["_pulled"] = {"as_of": as_of, "10-K": [k["accn"] for k in tenks], "10-Q": tenq["accn"]}
    return {k: v for k, v in f.items() if v is not None}


# ---------------------------------------------------------------------------
# Peer / history helpers
# ---------------------------------------------------------------------------

REVENUE_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"]
NET_INCOME_TAGS = ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"]
OPERATING_INCOME_TAGS = ["OperatingIncomeLoss"]
SHARES_TAGS = ["EntityCommonStockSharesOutstanding"]


def peer_fundamentals(cik, as_of):
    """TTM revenue, revenue growth, net income, operating income and shares as of a date."""
    cf = companyfacts(cik)
    year_ago = (_d(as_of) - timedelta(days=365)).isoformat()
    rev, rev_prev = ttm(cf, REVENUE_TAGS, as_of), ttm(cf, REVENUE_TAGS, year_ago)
    ni, oi = ttm(cf, NET_INCOME_TAGS, as_of), ttm(cf, OPERATING_INCOME_TAGS, as_of)
    sh = latest_instant(cf, SHARES_TAGS, as_of)
    return {
        "name": cf.get("entityName"),
        "revenue_ttm": rev[0] if rev else None,
        "period_end": rev[1] if rev else None,
        "revenue_growth": rev[0] / rev_prev[0] - 1 if rev and rev_prev else None,
        "net_income_ttm": ni[0] if ni else None,
        "operating_income_ttm": oi[0] if oi else None,
        "shares_m": sh[1] if sh else None,
    }


def eps_ttm_history(cik, dates):
    """diluted EPS (TTM) known on each date - for the historical P/E band."""
    cf = companyfacts(cik)
    out = {}
    for d in dates:
        v = ttm(cf, ["EarningsPerShareDiluted"], d, scale=1)
        out[d] = v[0] if v else None
    return out
