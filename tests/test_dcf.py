from dataclasses import replace

import numpy as np
import pytest

from valuation.dcf import BASE, V2_BASE, run_dcf_simple, stage_one, value


def _value(model, a, wacc, g=0.025):
    s1 = stage_one(model.drv, model.company, a)
    return value(s1, model.drv, a, wacc, g, debt=model.debt(a), cash=model.company["cash_and_sti"],
                 shares=model.shares(a), price=model.company["price"])


def test_v1_reproduces_original_number(model):
    # the v1 README quoted $404
    w = model.wacc(V2_BASE)["wacc"]
    assert run_dcf_simple(model.company, w, 0.025)["implied_share_price"] == pytest.approx(404.45, abs=0.01)


def test_v2_reproduces_original_number(model):
    assert model.price(V2_BASE) == pytest.approx(356.13, abs=0.01)


def test_value_driver_with_infinite_ronic_is_gordon_on_nopat(model):
    a = replace(V2_BASE, ronic=1e12)
    r = _value(model, a, 0.09)
    nopat_T = r["stage1"]["nopat"][-1]
    assert r["terminal_value"] == pytest.approx(nopat_T * 1.025 / (0.09 - 0.025), rel=1e-9)


def test_value_driver_with_ronic_equal_wacc_ignores_growth(model):
    # when new capital earns exactly WACC, growth adds no value: TV = NOPAT_{T+1} / WACC
    a = replace(V2_BASE, ronic=None)
    r = _value(model, a, 0.09)
    assert r["terminal_value"] == pytest.approx(r["stage1"]["nopat"][-1] * 1.025 / 0.09, rel=1e-9)


def test_mid_year_scales_ev_by_half_a_period(model):
    w = 0.09
    end = _value(model, replace(BASE, mid_year=False), w)["enterprise_value"]
    mid = _value(model, replace(BASE, mid_year=True), w)["enterprise_value"]
    assert mid / end == pytest.approx((1 + w) ** 0.5, rel=1e-9)


def test_zero_fade_is_two_stage(model):
    r = _value(model, replace(BASE, fade_years=0), 0.09)
    assert r["horizon_years"] == 5 and len(r["stage2"]["fcff"]) == 0


def test_stage2_growth_fades_to_terminal(model):
    r = _value(model, BASE, 0.09)
    g = r["stage2"]["growth"]
    assert len(g) == BASE.fade_years
    assert g[-1] == pytest.approx(0.025)
    assert np.all(np.diff(g) <= 1e-12)


def test_longer_hold_raises_value_when_roiic_beats_wacc(model):
    prices = [model.price(replace(BASE, hold_years=h)) for h in (0, 5, 10)]
    assert prices[0] < prices[1] < prices[2]


def test_fractional_hold_interpolates(model):
    lo, hi = model.price(replace(BASE, hold_years=3)), model.price(replace(BASE, hold_years=4))
    assert model.price(replace(BASE, hold_years=3.25)) == pytest.approx(lo + 0.25 * (hi - lo))


def test_warehouse_build_counts(model):
    s1 = stage_one(model.drv, model.company, BASE)
    assert s1["warehouses"][0] == pytest.approx(928 + BASE.net_openings)
    assert np.all(np.diff(s1["warehouses"]) > 0)


def test_negative_nwc_releases_cash_as_revenue_grows(model):
    s1 = stage_one(model.drv, model.company, BASE)
    assert np.all(s1["delta_nwc"] < 0)


def test_lease_adjustment_adds_debt_and_ebit(model):
    off = replace(BASE, lease_adjusted=False)
    assert model.debt(BASE) - model.debt(off) == pytest.approx(model.drv["operating_leases"])
    assert stage_one(model.drv, model.company, BASE)["ebit"][0] > stage_one(model.drv, model.company, off)["ebit"][0]


def test_dilution_adds_rsus(model):
    assert model.shares(BASE) - model.shares(replace(BASE, dilution=False)) == pytest.approx(2.035)


def test_higher_wacc_lowers_value(model):
    assert model.price(BASE, wacc=0.08) > model.price(BASE, wacc=0.09) > model.price(BASE, wacc=0.10)


def test_wacc_must_exceed_growth(model):
    with pytest.raises(ValueError):
        model.run(BASE, wacc=0.02, g=0.025)
