"""Sensitivity: how far final net worth, in today's dollars, moves when one input changes.
Every setting and on/off event must be in a table below; tests/test_sensitivity.py fails for a new one until it is."""
import json
from datetime import date
from functools import lru_cache

from fintracker.config import _dict_to_plan, _plan_to_dict
from fintracker.models import State
from fintracker.projections import _ORDER_BRACKET_FILL, _ORDER_CONVENTIONAL, ProjectionEngine
from fintracker.timeline import _PAY_CHANGES, _years_elapsed, resolve_plan

# Realistic low and high. The plan's own `ranges:` win.
_RANGES = {
    "annual_market_return": (0.07, 0.10), "expected_post_retirement_return": (0.04, 0.06),
    "annual_inflation_rate": (0.02, 0.04), "annual_healthcare_inflation_rate": (0.03, 0.06),
    "annual_salary_growth_rate": (0.02, 0.05), "partner_salary_growth_rate": (0.02, 0.05),
    "salary_real_decline_rate": (0, 0.02), "salary_growth_peak_age": (45, 60), "retirement_age": (60, 70),
    "annual_home_appreciation_rate": (0.02, 0.05), "interest_rate": (0.055, 0.075),
    "property_tax_rate": (0.0121, 0.0176), "maintenance_rate": (0.005, 0.02),
    "insurance": (4000, 9000), "monthly_hoa": (40, 250), "annual_rent_increase_rate": (0.02, 0.05),
    "annual_parent_care_cost": (0, 30000), "annual_disability_insurance_premium": (0, 3000),
    "annual_life_insurance_premium": (0, 2000), "one_time_upcoming_expenses": (0, 25000),
    "partner_annual_401k_contribution": (0, 20000), "annual_revenue": (0, 150000), "cash_buffer_months": (0, 12),
    "social_security_haircut": (0.5, 1), "social_security_claim_age": (62, 70),
    "spending_smile_slowgo_factor": (0.8, 1), "spending_smile_nogo_factor": (0.6, 1),
    "partner_social_security_claim_age": (62, 70), "life_expectancy_age": (85, 105), "medicare_start_age": (65, 67),
    "vacancy_rate": (0.05, 0.15), "building_share": (0.6, 0.9), "years_in_retirement": (20, 45), "pmi_rate": (0.003, 0.01),
}
# 20% (or 1 year, pet...) either side of the plan's value, like every amount in an event or failsafe; or this, if zero or blank.
_NEAR = dict(
    gross_annual_income=100000, spouse_gross_annual_income=100000, price=400000, down_payment=5000, loan_term_years=30,
    monthly_rent_received=4000, monthly_rent=2000, management_fee_rate=0.1, monthly_childcare=1500, monthly_cost=1500, num_pets=1,
    annual_pet_cost=2000, pets_until_age=75, annual_medical_oop=3000, medical_spouse_multiplier=1.8, medical_per_child_annual=1500,
    child_medical_until_age=26, annual_health_insurance_premium=5000, annual_life_insurance_death_benefit=500000,
    annual_self_ltc_cost=100000, self_ltc_years_before_death=3, annual_vacation=5000, monthly_other_recurring=500,
    annual_wedding_fund_per_child=2000, annual_401k_contribution=0.06, annual_roth_ira_contribution=7000, annual_hsa_contribution=4000,
    annual_529_contribution=5000, annual_brokerage_contribution=10000, taxable_dividend_yield=0.02, pension_pay_credit_pct=0.05,
    pension_interest_rate=0.05, match_pct=0.5, up_to_pct_of_salary=0.05, annual_cap=5000, vesting_years=3, profit_sharing_annual=5000,
    roth_conversion_annual_amount=20000, desired_annual_income=80000, retirement_withdrawal_tax_rate=0.24, annual_medicare_premium=2500,
    spending_smile_slowgo_age=75, spending_smile_nogo_age=85, annual_cost_per_child=35000, years_per_child=4, start_age=18,
    early_529_return=0.08, late_529_return=0.04, glide_path_years=10, expense_ratio=0.5, revenue_growth_rate=0.05,
    initial_investment=50000, start_year=2, sale_year=20, self_employed_health_insurance=10000, solo_401k_contribution=20000,
    sep_ira_contribution=20000, equity_multiple=3, ownership_pct=0.5, car_price=25000, loan_rate=0.065, replace_every_years=10,
    residual_value=5000, hand_down_age=16, num_cars=1, annual_insurance_per_car=1500, annual_maintenance_per_car=1000,
    annual_fuel_per_car=2000, annual_registration_per_car=200, down_payment_pct=0.2, buy_at_age=16)
_CHOICES = {"state": [s.value for s in State if s != State.OTHER],
            "roth_ladder_mode": ["fill_bracket", "pension"], "roth_ladder_top_rate": [0.22, 0.24, 0.32, 0.35],
            "retirement_withdrawal_order": [[*_ORDER_CONVENTIONAL], [*_ORDER_BRACKET_FILL]]}
# Facts, bookkeeping and how the plan is set up (and every `current_` balance): nothing here could turn out differently.
_FACTS = set("""name description notes birthday partner_birthday balances_as_of reference_year lock_to_reference costs_year projection_years
    ranges deadline deadlines filing_status bought live_in buy sell move_to child_birth_year_override num_children
    work_start_age min_401k_pct compounding_period_months auto_retire medical_auto_scale age_start age_end metric comparator
    match present_value social_security_annual_benefit partner_social_security_annual_benefit death_age_min death_age_max
    other_state_flat_rate""".split())
# Life events to try when the plan has none: your age when it starts, the oldest it could start, what to call it, then how
# many years until what ends it. Going back to work brings back the pay last set by an event, or else this part of `income`.
_PAY = {"income_change": "gross_annual_income", "partner_income_change": "spouse_gross_annual_income"}
_WHAT_IFS = {
    "stop_working": (40, 69, "What if you lose your job for a year", 1, "resume_working", "income_change"),
    "partner_stop_working": (40, 69, "What if your partner loses their job for a year", 1, "partner_resume_working", "partner_income_change"),
    "start_parent_care": (55, 75, "What if a parent needs care for 5 years", 5, "stop_parent_care"),
    "marriage": (32, 99, "What if you get married"), "new_child": (32, 45, "What if you have a child"),
    "new_pet": (32, 90, "What if you get a pet"),
}
# Words in the names of inputs you can only estimate; you decide the rest.
_ESTIMATES = ("_rate", "return", "inflation", "haircut", "multiplier", "insurance", "medical", "medicare", "cost",
              "hoa", "peak_age", "dividend", "income", "residual", "maintenance", "fuel", "registration", "smile",
              "match", "up_to", "pension", "ltc", "revenue", "expectancy", "working", "care")


def _inputs(node, path=()):
    """Every ``(path, name, value)`` in a saved plan that could turn out differently."""
    for name, value in node.items() if isinstance(node, dict) else enumerate(node):
        if name in _FACTS or str(name).startswith("current_"):
            continue
        if isinstance(value, dict) or (isinstance(value, list) and isinstance((value or [0])[0], dict)):
            yield from _inputs(value, (*path, name))
        else:
            yield path, name, value


def _years(event, events, first):
    """Up to 2 years either way, but never past another of the same person's job changes."""
    def workers(e):
        return {k.startswith("partner") for k in _PAY_CHANGES if e[k]}
    year, taken = event["year"], [e["year"] for e in events if e is not event and workers(e) & workers(event)]
    return [y for y in range(max(first, year - 2), year + 3) if year >= first
            and not any(min(y, year) <= t <= max(y, year) for t in taken)]


def _options(name, value, optional, events, first):
    """The other values to try for an input. For an ``optional`` event or failsafe, never whether it happens."""
    if name == "year":
        return _years(optional, events, first)
    if (not value and (optional or name == "life_expectancy_age")) or ("closing_cost" in name and not optional[name.split("er_")[0]]):
        return ()
    if isinstance(value, (bool, str)) or name in _CHOICES:
        return () if optional else _CHOICES.get(name, (True, False))
    if isinstance(value, list):      # years: all of them sooner or later
        return [[max(first, v + by) for v in value] for by in (-1, 1)]
    if name in _RANGES or not value:
        return _RANGES.get(name) or ((_NEAR.get(name),) if value is None else (0, _NEAR[name]))
    return (value - 1, value + 1) if isinstance(value, int) else (value * 0.8, value * 1.2)


def _what_ifs(saved, this_year, age):
    """Each of _WHAT_IFS the plan doesn't have, with the events that would add it."""
    events = sorted(saved["timeline_events"], key=lambda e: e["year"])
    for flag, (starts, oldest, text, *ending) in _WHAT_IFS.items():
        year = this_year + max(1, starts - age)
        pay = {k: [saved["income"][v], *(e[k] for e in events if e[k] and e["year"] <= year)][-1] for k, v in _PAY.items()}
        if age + year - this_year <= oldest and not any(e[flag] for e in events):
            yield flag, [{"year": year, "description": text, flag: True},
                         *({"year": year + n, "description": "", **{k: pay.get(k, True) for k in ending[1:]}} for n in ending[:1])]


@lru_cache(maxsize=5000)     # so that editing a range re-runs only its own row
def _final_net_worth(today, saved, added="[]", path=(), change="{}"):
    trial = node = json.loads(saved)
    for step in path:
        node = node[step]
    node.update(json.loads(change))
    trial["timeline_events"] += json.loads(added)
    last = ProjectionEngine(resolve_plan(_dict_to_plan(trial))).run_deterministic()[-1]
    return last.net_worth / last.cumulative_inflation


def _where(path, event) -> str:
    """The part of the plan an input is in, e.g. ``car`` or ``First child (year 3)``."""
    if event:
        return f"{event['description']} (year {event['year']})"
    return " ".join(str(p + 1 if isinstance(p, int) else p) for p in path)


def rank_inputs(plan) -> list[dict]:
    """Every input that moves the result, biggest swing first."""
    saved, today = _plan_to_dict(plan), date.today()
    this_year, events, rows = 1 + _years_elapsed(plan, today), saved["timeline_events"], []
    what_ifs = dict(_what_ifs(saved, this_year, today.year - plan.birthday.year if plan.birthday else 40))
    plan_text = json.dumps({**saved, "ranges": {}}, default=str, sort_keys=True)

    def moves(name, value, options, path=(), event=None, added=[]) -> bool:
        """Whether the input moves the result, along with any ``added`` events; if so, rank it."""
        where = ", ".join(w for w in (added and _where((), added[0]), _where(path, event)) if w)
        editable = type(value) in (int, float) and name != "year" and name not in _CHOICES
        options = (editable and plan.ranges.get(f"{where}: {name}")) or options
        results = {_final_net_worth(today, plan_text, json.dumps(added if path or v else []), path,
                                    json.dumps({name: v} if path and v != value else {})): v for v in (value, *options)}
        worst, best = min(results), max(results)
        if best - worst >= 1:
            rows.append(dict(where=where, name=name, now=value, options=options, editable=editable,
                             swing=best - worst, worst=results[worst], best=results[best],
                             kind="Estimate" if any(w in name for w in _ESTIMATES) else "You decide"))
        return best - worst >= 1

    for flag, added in what_ifs.items():
        moves(flag, False, (True,), added=added)
    for path, name, value in _inputs(saved):
        event = events[path[1]] if path[:1] == ("timeline_events",) else None
        options = _options(name, value, event or path[:1] == ("failsafes",), events, this_year + 1)
        # An input that does nothing alone may matter along with an event the plan doesn't have.
        if options and not moves(name, value, options, path, event) and not event:
            any(moves(name, value, options, path, added=added) for added in what_ifs.values())
    return sorted(rows, key=lambda r: -r["swing"])
