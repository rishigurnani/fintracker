"""Rent from a property: counted while you own it and live elsewhere, and taxed on its profit."""
import dataclasses
from datetime import date

import pytest

from fintracker.config import _dict_to_plan, _plan_to_dict
from fintracker.constants import TAX_YEAR
from fintracker.models import FilingStatus, IncomeProfile, Residence, RetirementProfile, State, TimelineEvent
from fintracker.projections import ProjectionEngine
from fintracker.tax_engine import _federal_income_tax
from fintracker.timeline import resolve_plan
from tests.builders import home, investments, make_plan, zero_lifestyle

DEPRECIATION = 275_000 * 0.8 / 27.5      # 8,000 a year


def _rental(rent=2_000, debt=0, bought=TAX_YEAR, **terms):
    """A $275k home with no tax, upkeep or insurance unless given."""
    return home(275_000, 275_000 - debt, 0.06, bought=bought, monthly_rent_received=rent,
                **{"property_tax_rate": 0.0, "insurance": 0, "maintenance_rate": 0.0, "vacancy_rate": 0.0, **terms})


def _plan(rental, pay=200_000, years=3, **kw):
    return make_plan(**{"income": IncomeProfile(pay, FilingStatus.SINGLE, State.TEXAS), "lifestyle": zero_lifestyle(),
                        "investments": investments(current_liquid_cash=1_000_000), "projection_years": years,
                        "properties": [rental], **kw})


def _years(plan):
    """(taxable rent, losses carried out, snapshot) for each year."""
    return [(s.rental_taxable, s.unused_rental_losses, snap) for s, snap in ProjectionEngine(plan).iter_years()]


def test_rent_is_reduced_by_vacancy_then_the_managers_fee():
    snap = _years(_plan(_rental(vacancy_rate=0.10, management_fee_rate=0.08)))[0][2]
    assert snap.annual_rental_income == pytest.approx(24_000 * 0.90 * 0.92)
    assert _dict_to_plan({"properties": [{"name": "A"}]}).properties[0].vacancy_rate == 0.10


def test_rent_grows_with_inflation_and_from_the_year_it_was_entered():
    plan = _plan(_rental(), costs_year=2026, investments=investments(annual_inflation_rate=0.03))
    snaps = ProjectionEngine(resolve_plan(plan, date(2028, 1, 1))).run_deterministic()
    assert [s.annual_rental_income for s in snaps[:2]] == pytest.approx([24_000 * 1.03 ** 2, 24_000 * 1.03 ** 3])


def test_rent_stops_while_you_live_there_and_once_it_is_sold():
    events = [TimelineEvent(2, "In", move_to="Home"), TimelineEvent(3, "Out", move_to="rent"), TimelineEvent(4, "Sell", sell="Home")]
    assert [s.annual_rental_income for _, _, s in _years(_plan(_rental(), years=4, timeline_events=events))] == [24_000, 0, 24_000, 0]


def test_only_profit_is_taxed_and_not_as_wages():
    costs = dict(property_tax_rate=0.01, insurance=1_000, maintenance_rate=0.01)
    with_rent, without = _years(_plan(_rental(debt=100_000, **costs)))[0], _years(_plan(_rental(rent=0, debt=100_000, **costs)))[0]
    interest = ProjectionEngine(_plan(_rental(debt=100_000)))._initial_state().homes[0].interest(1)
    assert with_rent[0] == pytest.approx(24_000 - interest - 2 * 2_750 - 1_000 - DEPRECIATION)
    assert with_rent[2].annual_fica_tax == without[2].annual_fica_tax
    assert with_rent[2].annual_federal_tax > without[2].annual_federal_tax
    assert with_rent[2].net_income - without[2].net_income == pytest.approx(
        24_000 - (with_rent[2].annual_tax_total - without[2].annual_tax_total))      # the rent itself is cash in


def test_a_rentals_interest_and_tax_are_not_also_itemized():
    engine = ProjectionEngine(_plan(_rental(debt=200_000, property_tax_rate=0.01)))
    itemized = engine._itemized_deductions(engine._initial_state(), 1, 1.0)
    assert (itemized.mortgage_interest, itemized.property_tax) == (0, 0)


@pytest.mark.parametrize("pay, allowed", [(90_000, 7_400), (150_000, 0), (145_000, 2_500)])
def test_losses_offset_other_income_only_up_to_the_allowance(pay, allowed):
    taxable, waiting, _ = _years(_plan(_rental(rent=50), pay=pay))[0]
    assert taxable == pytest.approx(-allowed) and waiting == pytest.approx(7_400 - allowed)


def test_unused_losses_reduce_later_profit():
    plan = _plan(_rental(rent=0.01), years=3, investments=investments(current_liquid_cash=1_000_000))
    engine = ProjectionEngine(plan)
    state = engine._initial_state()
    state.unused_rental_losses = 10_000
    state.homes[0].terms = dataclasses.replace(state.homes[0].terms, monthly_rent_received=2_000)
    engine._rentals(state, 1)
    assert engine._taxable_rent(state, 1e6) == pytest.approx(24_000 - DEPRECIATION - 10_000) and state.unused_rental_losses == 0


def _sale(rent, pay=400_000, appreciation=0.0, **kw):
    plan = _plan(_rental(rent=rent, **kw), pay=pay, years=3,
                 investments=investments(current_liquid_cash=1_000_000, annual_home_appreciation_rate=appreciation),
                 timeline_events=[TimelineEvent(3, "Sell", sell="Home", seller_closing_cost_rate=0.0)])
    return list(ProjectionEngine(plan).iter_years())[2]


def test_past_depreciation_is_taxed_at_no_more_than_25_percent_on_sale():
    state, high = _sale(2_000)
    assert state.recapture == pytest.approx(2 * DEPRECIATION) and state.realized_gains_ytd == 0
    never_rented = _sale(0)[1]
    assert high.annual_capital_gains_tax - never_rented.annual_capital_gains_tax == pytest.approx(
        2 * DEPRECIATION * (0.25 + 0.038))                                         # plus the investment-income surtax
    low = _sale(2_000, pay=60_000)[1].annual_capital_gains_tax - _sale(0, pay=60_000)[1].annual_capital_gains_tax
    tax = lambda income: _federal_income_tax(income, FilingStatus.SINGLE, 0.0, 0.0, 1.0)
    assert low == pytest.approx(tax(60_000 + 2 * DEPRECIATION) - tax(60_000))      # your own brackets, when lower


def test_price_growth_is_still_an_ordinary_capital_gain():
    state, _ = _sale(2_000, appreciation=0.10)
    assert state.realized_gains_ytd == pytest.approx(275_000 * 1.1 ** 2 - 275_000)


def test_selling_the_last_rental_uses_up_its_losses():
    state, _ = _sale(50)
    assert state.rental_taxable == pytest.approx(2 * DEPRECIATION - 2 * 7_400) and state.unused_rental_losses == 0


def test_depreciation_ends_after_27_and_a_half_years():
    owned = ProjectionEngine(_plan(_rental(bought=TAX_YEAR - 27)))._initial_state().homes[0]
    assert owned.depreciated == pytest.approx(27 * DEPRECIATION)
    assert [owned.depreciate(), owned.depreciate()] == pytest.approx([DEPRECIATION / 2, 0])


def test_a_home_you_live_in_has_not_been_depreciated():
    plan = _plan(_rental(bought=TAX_YEAR - 10), residence=Residence("Home"))
    assert ProjectionEngine(plan)._initial_state().homes[0].depreciated == 0


def test_opening_a_locked_plan_later_keeps_the_depreciation():
    plan = _plan(_rental(bought=2024), residence=Residence("Home"), years=10, reference_year=2026, lock_to_reference=True,
                 timeline_events=[TimelineEvent(2, "Out", move_to="rent")])
    later = ProjectionEngine(resolve_plan(plan, date(2030, 1, 1)))._initial_state().homes[0]
    assert later.depreciated == pytest.approx(3 * DEPRECIATION)       # 2027 to 2029


def test_rent_lowers_the_savings_retirement_needs():
    def required(rent):
        plan = _plan(_rental(rent=rent, maintenance_rate=0.10), years=10, retirement=RetirementProfile(current_age=64, retirement_age=65))
        return ProjectionEngine(plan).compute_retirement_readiness().required_balance
    assert required(1_000) < required(0)


def test_rental_settings_round_trip():
    plan = _plan(_rental(vacancy_rate=0.05, management_fee_rate=0.08, building_share=0.7))
    assert _dict_to_plan(_plan_to_dict(plan)).properties == plan.properties
