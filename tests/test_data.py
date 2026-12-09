"""The automated EDGAR pull (data/cache) must agree with the hard-coded filing
numbers, and the TTM / point-in-time logic must not leak future filings."""

import json

import pytest

from valuation import edgar
from valuation.config import CACHE_DIR
from valuation.data import SEC_FUNDAMENTALS, _int_keys
from valuation.refresh import compare_to_hardcoded


def _fact(start, end, val, form, filed):
    r = {"end": end, "val": val, "form": form, "filed": filed}
    if start:
        r["start"] = start
    return r


SYNTHETIC = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
    _fact("2024-09-02", "2025-08-31", 100e6, "10-K", "2025-10-08"),     # FY25
    _fact("2024-09-02", "2025-05-11", 70e6, "10-Q", "2025-06-05"),      # 36wk FY25
    _fact("2025-09-01", "2026-05-10", 80e6, "10-Q", "2026-06-03"),      # 36wk FY26
    _fact("2024-09-02", "2025-05-11", 70e6, "10-Q", "2026-06-03"),      # prior-yr column
    _fact("2025-09-01", "2026-08-30", 125e6, "10-K", "2026-10-07"),     # FY26 - filed after as-of
]}}}}}


def test_ttm_from_10q_ytd():
    val, end = edgar.ttm(SYNTHETIC, ["Revenues"], "2026-09-23")
    assert end == "2026-05-10"
    assert val == pytest.approx(100 + 80 - 70)


def test_ttm_ignores_filings_after_as_of():
    # a day after the FY26 10-K the annual number takes over
    assert edgar.ttm(SYNTHETIC, ["Revenues"], "2026-10-08")[0] == pytest.approx(125)


def test_annual_series_point_in_time():
    assert edgar.annual_series(SYNTHETIC, ["Revenues"], "2026-09-23") == {2025: 100}


@pytest.mark.skipif(not (CACHE_DIR / "cost_fundamentals.json").exists(), reason="no cached EDGAR pull")
def test_cached_edgar_pull_matches_hardcoded():
    cached = _int_keys(json.loads((CACHE_DIR / "cost_fundamentals.json").read_text()))
    assert compare_to_hardcoded(cached, SEC_FUNDAMENTALS) == []
