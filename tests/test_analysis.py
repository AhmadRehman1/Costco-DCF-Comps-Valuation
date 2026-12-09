import pytest

from valuation import analysis, montecarlo
from valuation.dcf import BASE


def test_bisect_finds_root():
    assert analysis.solve_bisect(lambda x: x ** 2, 0, 3, 4) == pytest.approx(2, abs=1e-5)


def test_bisect_returns_none_when_not_bracketed():
    assert analysis.solve_bisect(lambda x: x, 0, 1, 5) is None


def test_bridge_ends_at_base_case(model):
    bridge = analysis.valuation_bridge(model)
    assert bridge["Implied price"].iloc[-1] == pytest.approx(model.price(BASE))
    assert bridge.loc["+ value-driver terminal value", "Implied price"] == pytest.approx(356.13, abs=0.01)
    # each change column is the step-on-step difference
    assert bridge["Change"].iloc[1:].sum() == pytest.approx(bridge["Implied price"].iloc[-1] - bridge["Implied price"].iloc[0])


def test_scenarios_are_ordered(model):
    scen, _ = analysis.run_scenarios(model)
    p = scen["Implied price"]
    assert p["Bear"] < p["Base"] < p["Bull"]


def test_reverse_dcf_wacc_reprices_to_market(model):
    rev = analysis.reverse_dcf(model)
    assert model.price(BASE, wacc=rev["implied_wacc"]) == pytest.approx(model.company["price"], rel=1e-4)


def test_implied_hold_years_reprices_to_market(model):
    yrs, _ = analysis.implied_hold_years(model, 0.09)
    from dataclasses import replace
    assert model.price(replace(BASE, hold_years=yrs, hold_growth=0.09)) == pytest.approx(model.company["price"], rel=1e-3)


def test_monte_carlo_is_reproducible(model):
    a = montecarlo.run_monte_carlo(model, (0.4, 0.9), n=50, seed=7)
    b = montecarlo.run_monte_carlo(model, (0.4, 0.9), n=50, seed=7)
    assert a.equals(b)
    summary, drivers = montecarlo.summarise(a, model.company["price"])
    assert summary["p10"] <= summary["p50"] <= summary["p90"]
    assert set(drivers.index) == set(a.columns) - {"implied_price"}
