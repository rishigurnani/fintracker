"""
Calendar handling: which real year a plan's "Year N" means.

The engine only knows years from now (Year 1 = this year) and today's prices.
``resolve_plan`` converts a saved plan to both, once, before the engine runs: a
plan locked to its reference year has its years shifted, and costs entered at
``costs_year`` prices are raised to this year's (event amounts, to their event's year). Everything rolls over on January 1.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from datetime import date
from typing import Optional

from fintracker.constants import dollars_401k, limit_401k, tax_index
from fintracker.failsafes import _FS_RATIO_METRICS
from fintracker.models import CarProfile, FailsafeCondition, FinancialPlan, InvestmentProfile, Property, TimelineEvent

# Every plan field that counts from Year 1. Add new ones here.
_YEAR_FIELDS = {"projection_years", "year", "child_birth_year_override", "start_year", "end_year",
                "sale_year", "vesting_years", "next_purchase_years"}
# Every plan field in today's dollars, by the rate that raises it. Add new ones here.
_HEALTH_COSTS = {"annual_medical_oop", "medical_per_child_annual", "annual_health_insurance_premium",
                 "annual_self_ltc_cost", "annual_medicare_premium"}
_COSTS = {"annual_pet_cost", "annual_disability_insurance_premium", "annual_life_insurance_premium",
          "annual_vacation", "monthly_other_recurring", "annual_parent_care_cost", "monthly_childcare",
          "monthly_cost", "insurance", "social_security_annual_benefit", "partner_social_security_annual_benefit", "annual_cost_per_child", "desired_annual_income", "car_price",
          "annual_insurance_per_car", "annual_maintenance_per_car", "annual_fuel_per_car",
          "annual_registration_per_car", "threshold", "partner_income", "primary_income",
          "monthly_hoa", "monthly_rent_received", "one_time_income", "one_time_expense", "residual_value", "initial_investment", "annual_revenue"}
# What a past event no longer does: its cash is spent, and `income` holds today's pay.
_PAY_CHANGES = dict(income_change=None, partner_income_change=None, stop_working=False, resume_working=False,
                    partner_stop_working=False, partner_resume_working=False)
# The rate that grows each today's-dollar event amount to the event's year.
_EVENT_GROWTH = {
    "annual_salary_growth_rate": ("income_change",), "partner_salary_growth_rate": ("partner_income_change",),
    "annual_inflation_rate": ("extra_one_time_expense", "extra_one_time_income")}
_STALE_AFTER_DAYS = 92   # about 3 months
_STALE_NOTICE = """Balances are from {}, more than 3 months ago. Update these in your YAML file, then reload it:
- `income`: `gross_annual_income`, `spouse_gross_annual_income`
- `investments`: `current_liquid_cash`, `current_retirement_balance`, `current_partner_retirement_balance`, `current_brokerage_balance`, `current_roth_ira_balance`, `current_hsa_balance`, `current_529_balance`, `current_pension_balance`
- `business`: `annual_revenue`, once the business is running
- `balances_as_of`: set to today's date"""


def _years_elapsed(plan: FinancialPlan, today: date) -> int:
    return today.year - plan.reference_year if plan.lock_to_reference else 0


def _convert(value, change, owner=None, name: str = ""):
    """Copy of ``value`` with ``change(owner, field name, number)`` applied to every number inside."""
    if isinstance(value, list):
        return [_convert(v, change, owner, name) for v in value]
    if isinstance(value, dict):
        return {k: _convert(v, change, owner, k) for k, v in value.items()}
    if is_dataclass(value):
        return replace(value, **{f.name: _convert(getattr(value, f.name), change, value, f.name)
                                 for f in fields(value)})
    return change(owner, name, value) if type(value) in (int, float) else value


def _raise_costs(plan: FinancialPlan, today: date) -> FinancialPlan:
    """The plan with its today's-dollar costs moved from ``costs_year`` prices to this year's."""
    years, inv = today.year - (plan.costs_year or today.year), plan.investments

    def change(owner, name, value):
        fixed_dollars = (not getattr(owner, "present_value", True)
                         or getattr(owner, "metric", None) in _FS_RATIO_METRICS
                         # A running business's revenue is entered as it is now.
                         or (name == "annual_revenue" and owner.start_year <= _years_elapsed(plan, today)))
        if name in _HEALTH_COSTS:
            rate = inv.annual_healthcare_inflation_rate
        elif name == "monthly_rent":
            rate = owner.annual_rent_increase_rate
        elif (name in _COSTS and not fixed_dollars) or (name == "down_payment" and isinstance(owner, CarProfile)):
            rate = inv.annual_inflation_rate
        else:
            return value
        return value * (1 + rate) ** years
    return _convert(plan, change) if years else plan


def _shift_window(c: FailsafeCondition, n: int) -> FailsafeCondition:
    """An expired window must never arm; shifted to <= 0, its end would mean "forever"."""
    return replace(c, start_year=n + 2, end_year=n + 1) if 0 < (c.end_year or 0) <= n else c


def _event_year_dollars(ev: TimelineEvent, inv: InvestmentProfile, years: int) -> TimelineEvent:
    """The event with its today's-dollar amounts grown over the ``years`` since they were entered."""
    return replace(ev, **{name: getattr(ev, name) * (1 + getattr(inv, rate)) ** years
                          for rate, names in _EVENT_GROWTH.items() for name in names if getattr(ev, name)})


def _purchase_dollars(home: Property, years: int, inv: InvestmentProfile) -> Property:
    """A home bought by an event, at that year's price: today's dollars grown over the ``years`` since entered."""
    growth = (1 + inv.annual_home_appreciation_rate) ** years
    return replace(home, price=home.price * growth, down_payment=home.down_payment * growth)


def _lasting_part(ev: TimelineEvent) -> TimelineEvent:
    if ev.year >= 1:
        return ev
    return replace(ev, extra_one_time_expense=0.0, extra_one_time_income=0.0, **_PAY_CHANGES)


def resolve_plan(plan: FinancialPlan, today: Optional[date] = None) -> FinancialPlan:
    """The plan in years from now and today's prices, as the engine expects.

    Past events (year < 1) stay, reduced to what they left behind: the home, children,
    pets, marriage and changed contributions or spending.
    """
    today = today or date.today()
    n = _years_elapsed(plan, today)
    windows = [replace(f, conditions=[_shift_window(c, n) for c in f.conditions]) for f in plan.failsafes]
    shifted = _convert(_raise_costs(replace(plan, failsafes=windows), today),
                       lambda _, name, value: value - n if name in _YEAR_FIELDS else value)
    since_entry = today.year - (plan.costs_year or today.year)
    events = [_event_year_dollars(e, plan.investments, since_entry + e.year - 1) for e in shifted.timeline_events]
    buying = {e.buy: since_entry + e.year - 1 for e in events}
    homes = [_purchase_dollars(h, buying[h.name], plan.investments) if h.name in buying and not h.bought else h
             for h in shifted.properties]
    return replace(shifted, properties=homes, lock_to_reference=False, reference_year=today.year, costs_year=None,
                   projection_years=max(1, shifted.projection_years),
                   timeline_events=[_lasting_part(e) for e in events])


def year_label(plan: Optional[FinancialPlan], year: int, today: Optional[date] = None) -> str:
    """What a plan's Year ``year`` means, e.g. ``2028, you turn 32``."""
    today = today or date.today()
    calendar_year = today.year + year - 1 - (_years_elapsed(plan, today) if plan else 0)
    if plan and plan.birthday:
        return f"{calendar_year}, you turn {calendar_year - plan.birthday.year}"
    return str(calendar_year)


def _low_401k_notice(plan: FinancialPlan) -> list[str]:
    """Reminder when this year's 401(k), after any events, is below ``min_401k_pct`` of salary."""
    salary, k401 = plan.income.gross_annual_income, plan.investments.annual_401k_contribution
    for ev in sorted(plan.timeline_events, key=lambda e: e.year):
        if ev.year <= 1:
            salary = salary if ev.income_change is None else ev.income_change
            k401 = ev.amounts.get("annual_401k_contribution", k401)
    k401 = dollars_401k(k401, salary)
    age = plan.retirement.current_age if plan.retirement else None
    limit = limit_401k(age, tax_index(plan.reference_year, plan.investments.annual_inflation_rate))
    target = min(plan.investments.min_401k_pct * salary, limit)
    if k401 > target - 1:
        return []
    return [f"Your 401(k) is {k401 / salary:.1%} of your salary, below your "
            f"{plan.investments.min_401k_pct:.0%} minimum. Update `annual_401k_contribution` "
            f"to at least \\${target:,.0f} in your YAML file (in the event that last set it, if any)."]


def plan_notices(plan: FinancialPlan, today: Optional[date] = None) -> list[str]:
    """Reminders to update the YAML file: stale balances, past pay changes, a low 401(k)."""
    today = today or date.today()
    notices = _low_401k_notice(resolve_plan(plan, today))
    if plan.balances_as_of and (today - plan.balances_as_of).days > _STALE_AFTER_DAYS:
        notices.append(_STALE_NOTICE.format(plan.balances_as_of))
    past = [f"\n- {e.description} ({year_label(plan, e.year, today)})" for e in plan.timeline_events
            if e.year <= _years_elapsed(plan, today) and any(getattr(e, k) != v for k, v in _PAY_CHANGES.items())]
    if past:
        notices.append("These job and pay changes are in the past, so the projection uses `income` in your "
                       "YAML file instead. Update it to match, then remove them:" + "".join(past))
    return notices
