"""Floating vs locked-to-reference years, birthdays, and the update reminders."""
import dataclasses
from datetime import date

import pytest
import yaml

from fintracker.config import _dict_to_plan, _plan_to_dict
from fintracker.constants import LIMIT_401K, LIMIT_401K_CATCHUP
from fintracker.models import (
    BusinessProfile, CarProfile, CollegeProfile, EmployerMatch, Failsafe, FailsafeAction, FailsafeCondition, FilingStatus,
    HousingProfile, IncomeProfile, State, LifestyleProfile, RetirementProfile, TimelineEvent,
)
from fintracker.projections import ProjectionEngine
from fintracker.timeline import _YEAR_FIELDS, plan_notices, resolve_plan, year_label
from tests.builders import investments, make_plan

IN_2028 = date(2028, 3, 1)   # two years after the reference year


def _plan(locked=True, windows=(), **kw):
    conditions = [FailsafeCondition("net_worth", "below", 1e12, start_year=s, end_year=e) for s, e in windows]
    return make_plan(**{
        "timeline_events": [TimelineEvent(year=2, description="Wed", marriage=True),
                            TimelineEvent(year=3, description="Kid", new_child=True)],
        "failsafes": [Failsafe("fs", conditions, FailsafeAction(one_time_income=1_000))] if windows else [],
        "birthday": date(1996, 5, 24), "reference_year": 2026, "lock_to_reference": locked, **kw})


def test_locked_event_keeps_its_calendar_year():
    resolved = resolve_plan(_plan(), IN_2028)
    assert [(e.year, e.description) for e in resolved.timeline_events] == [(0, "Wed"), (1, "Kid")]
    assert resolved.projection_years == 8
    assert year_label(_plan(), 3, IN_2028) == year_label(resolved, 1, IN_2028) == "2028, you turn 32"


def test_floating_plan_never_shifts():
    plan = _plan(locked=False)
    assert resolve_plan(plan, IN_2028) == dataclasses.replace(plan, reference_year=2028)
    assert year_label(plan, 3, IN_2028) == "2030, you turn 34"
    assert plan_notices(plan, IN_2028) == []


def test_every_other_year_field_shifts():
    r = resolve_plan(_plan(
        investments=investments(employer_match=EmployerMatch(tiers=[], vesting_years=3)),
        business=BusinessProfile(start_year=12, sale_year=30),
        car=CarProfile(next_purchase_years=[4, 6]),
        timeline_events=[TimelineEvent(3, "Kid", new_child=True, child_birth_year_override=-1)]), IN_2028)
    assert r.investments.employer_match.vesting_years == 1
    assert (r.business.start_year, r.business.sale_year, r.car.next_purchase_years) == (10, 28, [2, 4])
    assert r.timeline_events[0].child_birth_year_override == -3


@pytest.mark.parametrize("window, fires", [((1, 2), False), ((1, 3), True), ((1, 0), True), ((1, None), True)])
def test_expired_failsafe_window_never_fires_but_open_ended_one_does(window, fires):
    def cash(plan):
        return ProjectionEngine(resolve_plan(plan, IN_2028)).run_deterministic()[-1].net_worth
    assert (cash(_plan(windows=[window])) > cash(_plan())) is fires


def test_field_names_all_exist():
    from fintracker import models
    from fintracker.timeline import _COSTS, _HEALTH_COSTS
    names = {f.name for c in vars(models).values() if dataclasses.is_dataclass(c) for f in dataclasses.fields(c)}
    assert _YEAR_FIELDS | _COSTS | _HEALTH_COSTS <= names


def _lived_in_plan():
    """Home, children, cars and spending changes that will be in the past by 2030."""
    return _plan(
        housing=HousingProfile(0, 0, 0.0, is_renting=True, monthly_rent=1_500, annual_rent_increase_rate=0.05,
                               annual_property_tax_rate=0.012, annual_maintenance_rate=0.01),
        lifestyle=LifestyleProfile(annual_vacation=8_000, annual_medical_oop=3_000, num_pets=1,
                                   annual_pet_cost=2_500, pets_until_age=40, annual_wedding_fund_per_child=4_000),
        investments=investments(current_liquid_cash=900_000, annual_market_return=0.07,
                                annual_inflation_rate=0.03, annual_healthcare_inflation_rate=0.05,
                                annual_home_appreciation_rate=0.035, annual_529_contribution=5_000),
        retirement=RetirementProfile(current_age=30, partner_current_age=27, retirement_age=65),
        car=CarProfile(num_cars=2, next_purchase_years=[2, 12], replace_every_years=15),
        timeline_events=[
            TimelineEvent(2, "Home", buy_home=True, new_home_price=600_000, new_home_down_payment=120_000,
                          new_home_interest_rate=0.06),
            TimelineEvent(2, "Wed", marriage=True), TimelineEvent(3, "Kid", new_child=True, extra_one_time_expense=9_000),
            TimelineEvent(4, "Trips", amounts={"annual_vacation": 12_000.0})],
        costs_year=2026, projection_years=30)


@pytest.mark.parametrize("opened", [2027, 2028, 2029, 2030, 2045])
def test_opening_the_plan_later_continues_the_same_life(opened):
    """The heart of locking: each calendar year looks the same whenever the plan is opened."""
    plan, n = _lived_in_plan(), opened - 2026
    first = ProjectionEngine(resolve_plan(plan, date(2026, 6, 1))).run_deterministic()[n:]
    aged = dataclasses.replace(plan, retirement=dataclasses.replace(plan.retirement, current_age=30 + n, partner_current_age=27 + n))
    later = ProjectionEngine(resolve_plan(aged, date(opened, 6, 1))).run_deterministic()
    assert len(first) == len(later)
    for field in ("annual_housing_cost", "home_value", "mortgage_balance", "annual_lifestyle_cost", "num_children",
                  "annual_car_payment", "car_purchase_cost", "annual_car_operating_cost", "filing_status",
                  "annual_medicare_cost", "annual_529_drawdown"):
        for a, b in zip(first, later):
            assert getattr(b, field) == pytest.approx(getattr(a, field), rel=1e-6), (field, opened + b.year - 1)


def test_past_purchases_are_not_paid_for_again():
    past = [dataclasses.replace(e, year=e.year - 5) for e in _lived_in_plan().timeline_events]
    plan = _plan(locked=False, timeline_events=past, investments=investments(current_liquid_cash=900_000))
    assert ProjectionEngine(resolve_plan(plan))._initial_state().brokerage_balance == 900_000


def test_costs_rise_from_their_entry_year_even_when_floating():
    r = resolve_plan(dataclasses.replace(
        _lived_in_plan(), lock_to_reference=False,
        failsafes=[Failsafe("fs", [FailsafeCondition("net_worth", "below", 100.0),
                                   FailsafeCondition("medical_burden_ratio", "above", 0.5)],
                            FailsafeAction(one_time_income=100.0, present_value=False))]), IN_2028)
    assert r.lifestyle.annual_vacation == pytest.approx(8_000 * 1.03 ** 2)
    assert r.lifestyle.annual_medical_oop == pytest.approx(3_000 * 1.05 ** 2)
    assert r.housing.monthly_rent == pytest.approx(1_500 * 1.05 ** 2)
    assert r.car.down_payment == pytest.approx(5_000 * 1.03 ** 2)
    assert r.timeline_events[3].amounts["annual_vacation"] == pytest.approx(12_000 * 1.03 ** 2)
    assert r.timeline_events[0].new_home_price == pytest.approx(600_000 * 1.035 ** 3)   # Year 2 is now 2029
    assert r.timeline_events[2].extra_one_time_expense == pytest.approx(9_000 * 1.03 ** 4)
    assert [c.threshold for c in r.failsafes[0].conditions] == pytest.approx([100 * 1.03 ** 2, 0.5])
    assert r.failsafes[0].action.one_time_income == 100.0
    assert r.investments.annual_529_contribution == 5_000 and r.lifestyle.annual_wedding_fund_per_child == 4_000


def test_pet_costs_stop_at_the_set_age():
    plan = _plan(locked=False, lifestyle=LifestyleProfile(num_pets=2, annual_pet_cost=1_000, pets_until_age=32),
                 retirement=RetirementProfile(current_age=30, retirement_age=65), timeline_events=[])
    assert [s.annual_lifestyle_cost for s in ProjectionEngine(plan).run_deterministic()[:4]] == [2_000, 2_000, 0, 0]


def test_past_pay_changes_and_stale_balances_are_reported():
    plan = _plan(balances_as_of=date(2027, 12, 1), timeline_events=[
        TimelineEvent(2, "Partner starts job", partner_income_change=90_000), TimelineEvent(2, "Wed", marriage=True)])
    (past,) = plan_notices(plan, IN_2028)
    assert "Partner starts job (2027, you turn 31)" in past and "Wed" not in past
    assert resolve_plan(plan, IN_2028).timeline_events[0].partner_income_change is None
    stale = plan_notices(_plan(balances_as_of=date(2026, 9, 1)), date(2026, 12, 22))
    assert len(stale) == 1 and "2026-09-01" in stale[0] and "`current_liquid_cash`" in stale[0]


@pytest.mark.parametrize("k401, events, warns", [
    (7_200, [], False), (7_100, [], True), (0.06, [], False), (0.05, [], True),
    (0.06, [TimelineEvent(1, "Raise", income_change=150_000)], False),       # a share rises with pay
    (7_200, [TimelineEvent(1, "Raise", income_change=150_000)], True),
    (3_000, [TimelineEvent(1, "Raise 401k", amounts={"annual_401k_contribution": 9_000.0})], False),
    (7_200, [TimelineEvent(2, "Later", amounts={"annual_401k_contribution": 0.0})], False),
    (34_000, [TimelineEvent(1, "Big raise", income_change=900_000)], False),   # at the IRS limit
])
def test_low_401k_warning_uses_this_years_amounts(k401, events, warns):
    plan = _plan(locked=False, timeline_events=events,
                 investments=investments(annual_401k_contribution=k401, min_401k_pct=0.06))   # salary $120k
    assert bool(plan_notices(plan)) is warns


def test_config_sets_ages_from_birthdays_and_round_trips():
    d = {"birthday": date(1996, 5, 24), "partner_birthday": "1999-09-02", "reference_year": 2026,
         "lock_to_reference": True, "balances_as_of": date(2026, 12, 22), "retirement": {}}
    plan = _dict_to_plan(d)
    this_year = date.today().year
    assert (plan.retirement.current_age, plan.retirement.partner_current_age) == (this_year - 1996, this_year - 1999)
    dumped = _plan_to_dict(plan)
    assert not {"current_age", "partner_current_age"} & set(dumped["retirement"])
    assert _dict_to_plan(yaml.safe_load(yaml.dump(dumped))) == plan


@pytest.mark.parametrize("d, message", [
    ({"retirement": {"current_age": 30}}, "no longer supported"),
    ({"lock_to_reference": True}, "reference_year"),
    ({"lock_to_reference": True, "reference_year": 9999}, "no later than this year"),
])
def test_config_rejects_missing_or_impossible_settings(d, message):
    with pytest.raises(ValueError, match=message):
        _dict_to_plan(d)


def test_event_amounts_are_todays_dollars_grown_to_their_year():
    plan = _plan(costs_year=2026, investments=investments(
        annual_inflation_rate=0.03, annual_home_appreciation_rate=0.035, annual_salary_growth_rate=0.04,
        partner_salary_growth_rate=0.05), timeline_events=[TimelineEvent(
            5, "All", income_change=100.0, partner_income_change=100.0, extra_one_time_expense=100.0,
            extra_one_time_income=100.0, buy_home=True, new_home_price=100.0, new_home_down_payment=20.0)])
    for opened in (date(2026, 6, 1), IN_2028):       # the same 2030 dollars whenever it is opened
        (e,) = resolve_plan(plan, opened).timeline_events
        assert (e.income_change, e.partner_income_change) == pytest.approx((100 * 1.04 ** 4, 100 * 1.05 ** 4))
        assert e.extra_one_time_expense == e.extra_one_time_income == pytest.approx(100 * 1.03 ** 4)
        assert (e.new_home_price, e.new_home_down_payment) == pytest.approx((100 * 1.035 ** 4, 20 * 1.035 ** 4))


def test_future_home_is_taxed_on_its_price_in_the_purchase_year():
    plan = _plan(housing=HousingProfile(0, 0, 0.0, is_renting=True, annual_property_tax_rate=0.01, annual_insurance=0,
                                        annual_maintenance_rate=0.0), investments=investments(
                     current_liquid_cash=2_000_000, annual_inflation_rate=0.03, annual_home_appreciation_rate=0.0),
                 timeline_events=[TimelineEvent(5, "Home", buy_home=True, new_home_price=500_000,
                                                new_home_down_payment=500_000, new_home_interest_rate=0.06)])
    snaps = ProjectionEngine(resolve_plan(plan, date(2026, 6, 1))).run_deterministic()
    assert [snaps[i].annual_housing_cost for i in (4, 5)] == pytest.approx([5_000, 5_150])


def test_hoa_starts_with_the_home_inflates_and_an_event_changes_it():
    def costs(hoa, amounts):
        plan = _plan(costs_year=2026, housing=HousingProfile(0, 0, 0.0, is_renting=True, monthly_rent=1_000,
                                                             annual_rent_increase_rate=0.0, monthly_hoa=hoa),
                     investments=investments(current_liquid_cash=2_000_000, annual_inflation_rate=0.03),
                     timeline_events=[TimelineEvent(2, "Home", buy_home=True, new_home_price=500_000,
                                                    new_home_down_payment=100_000, new_home_interest_rate=0.06),
                                      TimelineEvent(4, "Fee change", amounts=amounts)])
        return [s.annual_housing_cost for s in ProjectionEngine(resolve_plan(plan, date(2026, 6, 1))).run_deterministic()[:5]]
    added = [a - b for a, b in zip(costs(100.0, {"monthly_hoa": 50.0}), costs(0.0, {}))]
    assert added == pytest.approx([0, 1_200 * 1.03, 1_200 * 1.03 ** 2, 600 * 1.03 ** 3, 600 * 1.03 ** 4])


def test_partner_uses_their_own_age():
    plan = _plan(locked=False, timeline_events=[TimelineEvent(1, "Wed", marriage=True)], projection_years=6,
                 income=IncomeProfile(100_000, FilingStatus.SINGLE, State.TEXAS, spouse_gross_annual_income=100_000),
                 investments=investments(annual_salary_growth_rate=0.04, partner_salary_growth_rate=0.04,
                                         partner_annual_401k_contribution=99_000, salary_growth_peak_age=65),
                 retirement=RetirementProfile(current_age=64, partner_current_age=47, retirement_age=80,
                                              annual_medicare_premium=1_000))
    engine = ProjectionEngine(plan)
    snaps = engine.run_deterministic()
    assert [engine._medicare_enrolled(True, y) for y in (1, 2, 18, 19)] == [0, 1, 1, 2]
    assert [round(s.annual_retirement_contributions) for s in snaps[2:4]] == [LIMIT_401K, LIMIT_401K_CATCHUP]
    assert snaps[1].gross_income == pytest.approx(100_000 + 104_000)      # yours is flat from 65, theirs grows


def test_hsa_and_529_savings_are_counted_and_saved():
    plan = _dict_to_plan({"investments": {"current_hsa_balance": 5_000, "current_529_balance": 7_000}})
    state = ProjectionEngine(plan)._initial_state()
    assert (state.hsa_balance, state.college_529_balance) == (5_000, 7_000)
    assert _plan_to_dict(plan)["investments"]["current_529_balance"] == 7_000
    assert "`current_529_balance`" in plan_notices(_plan(balances_as_of=date(2026, 1, 1)), date(2026, 12, 1))[0]


def test_business_amounts_are_todays_dollars_until_it_starts():
    biz = BusinessProfile(annual_revenue=200_000, expense_ratio=0.5, revenue_growth_rate=0.06, equity_multiple=1,
                          start_year=4, initial_investment=100_000)

    def equity(business, year):
        plan = _plan(business=business, costs_year=2026, investments=investments(annual_inflation_rate=0.03))
        snaps = ProjectionEngine(resolve_plan(plan, date(year, 3, 1))).run_deterministic()
        return {year + s.year - 1: s.business_equity for s in snaps}
    first = 100_000 * 1.03 ** 3   # profit in 2029, the first year
    for opened in (2026, 2028, 2029):
        seen = equity(biz, opened)
        assert (seen[2029], seen[2030]) == pytest.approx((first, first * 1.06))
    assert equity(biz, 2030)[2030] == 100_000   # running: revenue is entered as it is now

    def net_worth(investment):
        plan = _plan(business=dataclasses.replace(biz, annual_revenue=0, initial_investment=investment),
                     investments=investments(current_brokerage_balance=1e6, annual_inflation_rate=0.03, annual_market_return=0.0))
        return ProjectionEngine(resolve_plan(plan, date(2026, 3, 1))).run_deterministic()[3].net_worth
    assert net_worth(0) - net_worth(100_000) == pytest.approx(100_000 * 1.03 ** 3)


def test_529_turns_safer_before_the_oldest_childs_college_whenever_opened():
    def switch(opened):
        def balances(late):
            plan = _plan(investments=investments(current_529_balance=10_000.0), projection_years=30,
                         college=CollegeProfile(start_age=18, glide_path_years=10, late_529_return=late))
            snaps = ProjectionEngine(resolve_plan(plan, date(opened, 3, 1))).run_deterministic()
            return {opened + s.year - 1: s.college_529_balance for s in snaps}
        a, b = balances(0.04), balances(0.0)
        return next(y for y in a if a[y] != b[y])
    assert [switch(y) for y in (2026, 2028, 2031)] == [2036] * 3   # born 2028, college 2046


def test_old_car_sells_for_an_inflated_price():
    plan = _plan(car=CarProfile(residual_value=5_000, next_purchase_years=[4]), timeline_events=[],
                 investments=investments(annual_inflation_rate=0.03))
    snaps = ProjectionEngine(resolve_plan(plan, date(2026, 3, 1))).run_deterministic()
    assert snaps[3].car_sale_proceeds == pytest.approx(5_000 * 1.03 ** 3)
