"""Sensitivity: how far final net worth, in today's dollars, moves when one input changes."""
from copy import deepcopy
from datetime import date

from fintracker.config import _dict_to_plan, _plan_to_dict
from fintracker.models import State
from fintracker.projections import ProjectionEngine
from fintracker.timeline import _PAY_CHANGES, _years_elapsed, resolve_plan

# Realistic low and high, where 20% either side of the plan's value isn't. The plan's own `ranges:` win.
_RANGES = {
    "annual_market_return": (0.07, 0.10), "expected_post_retirement_return": (0.04, 0.06),
    "annual_inflation_rate": (0.02, 0.04), "annual_healthcare_inflation_rate": (0.03, 0.06),
    "annual_salary_growth_rate": (0.02, 0.05), "partner_salary_growth_rate": (0.02, 0.05),
    "salary_real_decline_rate": (0, 0.02), "salary_growth_peak_age": (45, 60), "retirement_age": (60, 70),
    "annual_home_appreciation_rate": (0.02, 0.05), "new_home_interest_rate": (0.055, 0.075),
    "annual_property_tax_rate": (0.0121, 0.0176), "annual_maintenance_rate": (0.005, 0.02),
    "annual_insurance": (4000, 9000), "monthly_hoa": (40, 250), "annual_rent_increase_rate": (0.02, 0.05),
    "annual_parent_care_cost": (0, 30000), "annual_disability_insurance_premium": (0, 3000),
    "annual_life_insurance_premium": (0, 2000), "one_time_upcoming_expenses": (0, 25000),
    "partner_annual_401k_contribution": (0, 20000), "annual_revenue": (0, 150000), "cash_buffer_months": (0, 12),
    "social_security_haircut": (0.5, 1), "social_security_claim_age": (62, 70),
    "spending_smile_slowgo_factor": (0.8, 1), "spending_smile_nogo_factor": (0.6, 1),
}
_CHOICES = {"state": [s.value for s in State if s != State.OTHER],
            "roth_ladder_mode": ["fill_bracket", "pension"], "roth_ladder_top_rate": [0.22, 0.24, 0.32, 0.35]}
# Facts, bookkeeping and the plan's shape: nothing here could turn out differently.
_SKIP = {"lock_to_reference", "reference_year", "costs_year", "projection_years", "filing_status", "is_renting",
         "other_state_flat_rate", "failsafes", "deadlines", "deadline", "ranges", "life_expectancy_age",
         "years_in_retirement", "work_start_age", "auto_retire", "medical_auto_scale", "medicare_start_age",
         "compounding_period_months", "age_start", "age_end", "min_401k_pct", "next_purchase_years"}
# Words in the names of inputs you can only estimate; you decide the rest.
_ESTIMATES = ("_rate", "return", "inflation", "haircut", "multiplier", "insurance", "medical", "medicare", "cost",
              "hoa", "peak_age", "dividend", "income", "residual", "maintenance", "fuel", "registration", "smile",
              "match", "up_to", "pension", "ltc", "revenue")


def _inputs(node, path=()):
    """Every ``(path, name, value)`` in a saved plan that could turn out differently."""
    for name, value in node.items() if isinstance(node, dict) else enumerate(node):
        if name in _SKIP or str(name).startswith("current_"):
            continue
        if isinstance(value, (dict, list)):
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


def _low_high(name, value):
    """A realistic low and high for a number; nothing for a zero that has no range of its own."""
    if name in _RANGES or not value:
        return _RANGES.get(name, ())
    return (value - 1, value + 1) if isinstance(value, int) else (value * 0.8, value * 1.2)


def _choices(name, value, event, events, first):
    """The values to try for an input that isn't a plain number; for an event, when it happens but not whether."""
    if event:
        return _years(event, events, first) if name == "year" else ()
    return _CHOICES.get(name, (True, False) if isinstance(value, bool) else ())


def _final_net_worth(saved, path=(), **change):
    trial = node = deepcopy(saved)
    for key in path:
        node = node[key]
    node.update(change)
    last = ProjectionEngine(resolve_plan(_dict_to_plan(trial))).run_deterministic()[-1]
    return last.net_worth / last.cumulative_inflation


def _where(path, event) -> str:
    """The part of the plan an input is in, e.g. ``car`` or ``First child (year 3)``."""
    if event:
        return f"{event['description']} (year {event['year']})"
    return " ".join(str(p + 1 if isinstance(p, int) else p) for p in path)


def rank_inputs(plan) -> list[dict]:
    """Every input that moves the result, biggest swing first."""
    saved, first = _plan_to_dict(plan), 2 + _years_elapsed(plan, date.today())
    base, events, rows = _final_net_worth(saved), saved["timeline_events"], []
    for path, name, value in _inputs(saved):
        event = events[path[1]] if path[:1] == ("timeline_events",) else None
        where = _where(path, event)
        editable = type(value) in (int, float) and name != "year" and name not in _CHOICES
        options = (plan.ranges.get(f"{where}: {name}") or _low_high(name, value) if editable
                   else _choices(name, value, event, events, first))
        results = {base: value, **{_final_net_worth(saved, path, **{name: o}): o for o in options}}
        worst, best = min(results), max(results)
        if best - worst >= 1:
            rows.append(dict(where=where, name=name, now=value, options=options, editable=editable,
                             swing=best - worst, worst=results[worst], best=results[best],
                             kind="Estimate" if any(w in name for w in _ESTIMATES) else "You decide"))
    return sorted(rows, key=lambda r: -r["swing"])
