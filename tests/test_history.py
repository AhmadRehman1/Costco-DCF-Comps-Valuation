import pytest


def test_revenue_ties_to_10k(history):
    # total revenue reported in the FY25 10-K
    assert history.loc[2025, "revenue"] == 275_235


def test_operating_nwc_fy25(history):
    # (38,380 - 14,161 - 1,123) - (37,108 - 75)
    assert history.loc[2025, "nwc"] == pytest.approx(23_096 - 37_033)
    assert history.loc[2025, "nwc"] < 0


def test_fcff_waterfall_fy25(history):
    nopat = 10_383 * 0.75
    dnwc = history.loc[2025, "nwc"] - history.loc[2024, "nwc"]
    assert history.loc[2025, "fcff"] == pytest.approx(nopat + 2_426 - 5_498 - dnwc)


def test_v1_proxy_matches_original_fcf(history, company):
    for y, v in company["fcf_history"].items():
        assert history.loc[y, "ocf_minus_capex"] == v


def test_ttm_revenue_matches_market_data(drivers, company):
    assert drivers["ttm_revenue"] == pytest.approx(company["revenue_ttm"])


def test_membership_fees_about_half_of_ebit(history):
    assert 0.45 < history.loc[2025, "fee_share_of_ebit"] < 0.6
