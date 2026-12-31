"""Owning several homes: each keeps its own loan, costs and equity; events say what is bought, sold and lived in."""
from datetime import date

import pytest

from fintracker.config import _dict_to_plan, _plan_to_dict
from fintracker.constants import MORTGAGE_INTEREST_DEBT_LIMIT, TAX_YEAR
from fintracker.models import FilingStatus, IncomeProfile, Residence, State, TimelineEvent
from fintracker.projections import ProjectionEngine
from fintracker.timeline import resolve_plan
from tests.builders import home, investments, make_plan, owning, zero_lifestyle


def _plan(**kw):
    return make_plan(**{"income": IncomeProfile(300_000, FilingStatus.SINGLE, State.TEXAS), "lifestyle": zero_lifestyle(),
                        "investments": investments(current_liquid_cash=1_000_000), "projection_years": 6, **kw})


def _run(**kw):
    return ProjectionEngine(_plan(**kw)).run_deterministic()


CABIN = home(300_000, 60_000, 0.05, name="Cabin", property_tax_rate=0.02, insurance=1_000, maintenance_rate=0.0, monthly_hoa=100)


def test_buying_a_second_home_keeps_the_first():
    buy = TimelineEvent(3, "Cabin", buy="Cabin", buyer_closing_cost_rate=0.0)
    one, two = _run(**owning(400_000, 100_000, 0.06)), _run(**owning(400_000, 100_000, 0.06, more=[CABIN]), timeline_events=[buy])
    cabin = _run(properties=[CABIN], timeline_events=[buy])
    assert two[1].home_value == one[1].home_value > 0
    for field in ("home_value", "home_equity", "mortgage_balance", "annual_housing_cost"):
        for i in (2, 5):
            assert getattr(two[i], field) == pytest.approx(getattr(one[i], field) + getattr(cabin[i], field)), field
    assert not two[2].is_renting


def test_each_home_has_its_own_tax_insurance_and_hoa():
    costs = [_run(**owning(300_000, 300_000, 0.0, property_tax_rate=t, insurance=ins, maintenance_rate=0.0, monthly_hoa=hoa),
                  timeline_events=[TimelineEvent(2, "Fee", amounts={"monthly_hoa": 50.0})])[i].annual_housing_cost
             for t, ins, hoa in ((0.01, 0, 0), (0.02, 1_000, 100)) for i in (0, 1)]
    assert costs == pytest.approx([3_000, 3_600, 8_200, 7_600])


def test_a_hoa_event_changes_only_the_home_you_live_in():
    def cost(hoa):
        both = owning(300_000, 300_000, 0.0, monthly_hoa=10, more=[home(1, 1, 0.0, name="Condo", bought=TAX_YEAR, monthly_hoa=70)])
        return _run(**both, timeline_events=[TimelineEvent(2, "Fee", amounts={"monthly_hoa": hoa})])[1].annual_housing_cost
    assert cost(110.0) - cost(10.0) == pytest.approx(1_200)


def test_you_can_rent_while_owning_and_move_between_the_two():
    s = _run(properties=[home(300_000, 300_000, 0.0, bought=TAX_YEAR, property_tax_rate=0.01, insurance=0, maintenance_rate=0.0)],
             residence=Residence(monthly_rent=1_000, annual_rent_increase_rate=0.0),
             timeline_events=[TimelineEvent(2, "In", move_to="Home"), TimelineEvent(4, "Out", move_to="rent")])
    assert [x.annual_housing_cost for x in s[:4]] == pytest.approx([15_000, 3_000, 3_000, 15_000])
    assert [x.is_renting for x in s[:4]] == [True, False, False, True]


def test_only_the_home_you_live_in_gets_the_sale_exclusion():
    def tax(live_in):
        plan = _plan(properties=[home(100_000, 100_000, 0.0, bought=TAX_YEAR)], residence=Residence(live_in), projection_years=5,
                     investments=investments(current_liquid_cash=1_000_000, annual_home_appreciation_rate=0.20),
                     timeline_events=[TimelineEvent(5, "Sell", sell="Home", seller_closing_cost_rate=0.0)])
        return ProjectionEngine(plan).run_deterministic()[4]
    lived_in, second_home = tax("Home"), tax(None)
    assert second_home.annual_capital_gains_tax > lived_in.annual_capital_gains_tax
    assert lived_in.home_value == 0 and lived_in.is_renting


def test_interest_limit_applies_to_all_loans_together():
    loans = [home(1_000_000, 400_000, 0.06, name=n, bought=TAX_YEAR) for n in "AB"]
    engine = ProjectionEngine(_plan(properties=loans, residence=Residence("A"), projection_years=1))
    state, _ = next(engine.iter_years())
    interest, debt = sum(h.interest(1) for h in state.homes), sum(h.balance(1) + h.balance(2) for h in state.homes) / 2
    assert debt > MORTGAGE_INTEREST_DEBT_LIMIT
    assert engine._itemized_deductions(state, 1, 1.0).mortgage_interest == pytest.approx(
        interest * MORTGAGE_INTEREST_DEBT_LIMIT / debt)


def test_a_home_you_already_own_continues_its_loan_and_growth():
    grow = investments(current_liquid_cash=500_000, annual_home_appreciation_rate=0.03)
    new = _run(**owning(400_000, 80_000, 0.06), investments=grow)
    old = _run(properties=[home(400_000, 80_000, 0.06, bought=TAX_YEAR - 3)], residence=Residence("Home"), investments=grow)
    for field in ("home_value", "mortgage_balance"):
        assert getattr(old[0], field) == pytest.approx(getattr(new[3], field)), field


def test_a_locked_plan_keeps_what_you_paid_for_a_home_you_own():
    plan = _plan(properties=[home(400_000, 80_000, 0.06, bought=2024), CABIN], residence=Residence("Home"),
                 costs_year=2026, reference_year=2026, lock_to_reference=True,
                 investments=investments(annual_home_appreciation_rate=0.04),
                 timeline_events=[TimelineEvent(4, "Cabin", buy="Cabin")])
    owned, later = resolve_plan(plan, date(2027, 1, 1)).properties
    assert owned.price == 400_000 and later.price == pytest.approx(300_000 * 1.04 ** 3)


def test_properties_round_trip():
    plan = _plan(**owning(400_000, 80_000, 0.06, more=[CABIN]), timeline_events=[
        TimelineEvent(4, "Swap", sell="Home", buy="Cabin", move_to="Cabin")])
    plan.properties[0].bought = 2020
    again = _dict_to_plan(_plan_to_dict(plan))
    assert (again.properties, again.residence, again.timeline_events) == (plan.properties, plan.residence, plan.timeline_events)


@pytest.mark.parametrize("plan, message", [
    ({"housing": {"is_renting": True}}, "no longer supported"),
    ({"timeline_events": [{"year": 1, "buy_home": True}]}, "no longer supported"),
    ({"properties": [{"name": "A"}, {"name": "A"}]}, "own name"),
    ({"properties": [{"name": "A", "bought": 9999}]}, "already own"),
    ({"properties": [{"name": "A"}], "residence": {"live_in": "A"}}, "year you `bought`"),
    ({"timeline_events": [{"year": 1, "description": "Go", "buy": "B"}]}, "must buy a listed property"),
    ({"properties": [{"name": "A", "bought": 2020}], "timeline_events": [{"year": 1, "buy": "A"}]}, "don't own yet"),
    ({"properties": [{"name": "A"}], "timeline_events": [{"year": 1, "sell": "A"}]}, "sell one you do"),
    ({"properties": [{"name": "A"}], "timeline_events": [{"year": 2, "buy": "A"}, {"year": 1, "move_to": "A"}]}, "don't own then"),
])
def test_mistakes_are_explained(plan, message):
    with pytest.raises(ValueError, match=message):
        _dict_to_plan(plan)
