import pytest

from valuation import wacc as W


def test_capm():
    assert W.cost_of_equity(0.86, 0.0496, 0.045) == pytest.approx(0.0496 + 0.86 * 0.045)


def test_cost_of_debt_is_tax_affected():
    assert W.cost_of_debt_aftertax(0.05, spread=0.005, tax_rate=0.25) == pytest.approx(0.055 * 0.75)


def test_wacc_weights_and_blend():
    w = W.wacc(market_cap=900, debt=100, beta=1.0, risk_free_rate=0.04, erp=0.05)
    assert w["weight_equity"] + w["weight_debt"] == pytest.approx(1)
    assert w["weight_equity"] == pytest.approx(0.9)
    assert w["wacc"] == pytest.approx(0.9 * 0.09 + 0.1 * w["cost_of_debt_aftertax"])


def test_implied_beta_inverts_wacc():
    w = W.wacc(market_cap=900, debt=100, beta=0.7, risk_free_rate=0.04)
    assert W.implied_beta_from_wacc(w["wacc"], w, 0.04) == pytest.approx(0.7)


def test_unlever_relever_round_trip():
    assert W.relever(W.unlever(0.9, 0.4), 0.4) == pytest.approx(0.9)


def test_blume():
    assert W.blume_adjust(1.0) == pytest.approx(1.0)
    assert W.blume_adjust(0.5) == pytest.approx(0.665)
