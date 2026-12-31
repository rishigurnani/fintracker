"""
What the plan needs you to do, year by year. Read-only: planner.py shows it.

``plan_decisions`` runs the same projection as the net-worth app and turns each year into
decisions of four kinds: "once" (events, purchases, retiring), "yearly" (contributions),
"limit" (spending the projection counts on) and "watch" (failsafes). ``own_tasks`` adds yours ("task").
Amounts are in the dollars of their own year.
"""
from __future__ import annotations

import re
from calendar import monthrange
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Iterator, NamedTuple, Optional

from fintracker.models import Deadline, FailsafeAction, FailsafeCondition, FinancialPlan, State, TimelineEvent
from fintracker.projections import EngineState, ProjectionEngine, YearlySnapshot
from fintracker.timeline import resolve_plan


@dataclass(frozen=True)
class Decision:
    kind: str        # "once" | "yearly" | "limit" | "watch" | "task"
    key: str         # names the decision in the YAML's `deadlines:`
    title: str
    detail: str = ""
    deadline: Optional[Deadline] = None
    year: int = 0    # calendar year

    @property
    def id(self) -> str:
        return f"{self.year}/{self.key}"

    def is_overdue(self, today: date) -> bool:
        return self.deadline.date < today if self.deadline else self.year < today.year


class _Year(NamedTuple):
    """One projected year: the engine, its live state, and the finished snapshot."""
    engine: ProjectionEngine
    plan: FinancialPlan
    state: EngineState
    snap: YearlySnapshot
    calendar: int
    owned_home: bool        # at the start of the year
    kid_cars_before: int

    @property
    def age(self) -> Optional[int]:
        return self.engine._age_in_year(self.snap.year)

    def nominal(self, todays_dollars: float) -> float:
        return todays_dollars * self.snap.cumulative_inflation

    def by_dec_31(self, reason: str) -> Deadline:
        return Deadline(date(self.calendar, 12, 31), reason)

    def by_tax_day(self, reason: str) -> Deadline:
        return Deadline(date(self.calendar + 1, 4, 15), reason)


def _usd(v: float) -> str:
    return f"${v:,.0f}"


def _about(v: float) -> str:
    """An amount only the projection knows, rounded so it doesn't look exact."""
    return f"about ${round(v, -3):,.0f}" if v >= 1_000 else f"about ${v:,.0f}"


def _filled(templates, scale: float = 1.0) -> list[str]:
    """Each (text, amount) with its amount filled in, skipping those without one."""
    return [text.format(_usd(v * scale)) for text, v in templates if v is not None]


def _day(year: int, month: int, day: int) -> date:
    """The date, moved back to the month's last day when it doesn't exist (Feb 29)."""
    return date(year, month, min(day, monthrange(year, month)[1]))


# ---------------------------------------------------------------------------
# One-time decisions
# ---------------------------------------------------------------------------

def _setting(name: str, v: float) -> str:
    return f"{v * 100:.4g}% of pay" if "401k" in name and 0 < v <= 1 else _usd(v)


def _event_detail(ev: TimelineEvent, y: _Year) -> str:
    parts = []
    if ev.buy_home:
        price, down = y.state.home_price_ref, ev.new_home_down_payment or y.state.home_price_ref * 0.20
        parts.append(f"Pay at most {_usd(price)}, with {_usd(down)} down at "
                     f"{y.state.mortgage_interest_rate:.2%} or lower, "
                     f"plus {_usd(price * ev.buyer_closing_cost_rate)} in closing costs")
        if ev.sell_current_home and y.owned_home:
            parts.append("Sell your current home")
    parts += _filled((("Your pay: {} a year", ev.income_change), ("Partner's pay: {} a year", ev.partner_income_change),
                      ("Spend at most {}", ev.extra_one_time_expense or None),
                      ("Bring in {}", ev.extra_one_time_income or None)))
    parts += [f"Set {name.replace('_', ' ')} to {_setting(name, v)}" for name, v in ev.amounts.items()]
    return ". ".join(parts)


def _medicare_deadline(birthday: date) -> Deadline:
    """End of the 7-month sign-up window: 3 months after the month you turn 65."""
    turns = _day(birthday.year + 65, birthday.month, birthday.day) - timedelta(days=1)  # born on the 1st: a month early
    year, month = turns.year + (turns.month + 2) // 12, (turns.month + 2) % 12 + 1
    return Deadline(_day(year, month, 31), "Your sign-up window closes then, and signing up late raises the premium for life. "
                                           "Sign up before your birthday month to avoid a gap in coverage.")


def _person_milestones(y: _Year, partner: bool) -> Iterator[Decision]:
    rp, suffix = y.plan.retirement, "_partner" if partner else ""
    age = y.engine._age_in_year(y.snap.year, partner)
    born = y.plan.partner_birthday if partner else y.plan.birthday
    if age == rp.medicare_start_age:
        yield Decision("once", "medicare" + suffix, "Sign your partner up for Medicare" if partner else "Sign up for Medicare",
                       deadline=_medicare_deadline(born) if born and age == 65 else None)
    claim = (rp.partner_social_security_claim_age if partner else rp.social_security_claim_age) or rp.retirement_age
    if age == claim:
        yield Decision("once", "social_security" + suffix, f"Claim your {'partner’s ' * partner}Social Security at {claim}",
                       deadline=Deadline(_day(born.year + 70, born.month, born.day), "Benefits stop growing at 70.")
                       if born and claim == 70 else None)


def _once(y: _Year) -> Iterator[Decision]:
    plan, state, year = y.plan, y.state, y.snap.year
    for ev in plan.events_for_year(year):
        deadline = ev.deadline
        if ev.marriage and deadline is None:
            deadline = y.by_dec_31("Being married on December 31 gets you joint tax brackets for the whole year.")
        yield Decision("once", ev.description, ev.description, _event_detail(ev, y), deadline)
        if ev.marriage:
            yield Decision("once", "beneficiaries", "Review beneficiaries on your 401(k), pension and brokerage",
                           "After the wedding. These usually go to whoever is named on the account, even if a will says otherwise")
    if plan.income.state == State.GEORGIA and any(ev.buy_home for ev in plan.events_for_year(year - 1)):
        yield Decision("once", "homestead", "Apply for the homestead exemption with your county",
                       "Lowers property tax on the home you live in. Apply once per home",
                       Deadline(date(y.calendar, 4, 1), "Georgia's cutoff to lower this year's property tax, "
                                                        "if you owned and lived in the home on January 1."))

    car = plan.car
    for i, c in enumerate(state.cars, 1):
        if c["next_buy_year"] - car.replace_every_years == year:
            yield Decision("once", f"car_{i}", f"Buy car {i} for no more than {_usd(y.nominal(car.car_price))}",
                           f"Put {_usd(y.nominal(car.down_payment))} down. "
                           f"Finance the rest over {car.loan_term_years} years at {car.loan_rate:.2%} or lower")
    for loan in state.kid_car_loans[y.kid_cars_before:]:
        n = loan["child_idx"] + 1
        yield Decision("once", f"kid_car_{n}", f"Buy child {n}'s first car for no more than "
                                               f"{_usd(y.nominal(car.kids_car.car_price))}")

    biz = plan.business
    if biz and year == biz.start_year:
        yield Decision("once", "business_start", f"Start the business with {_usd(y.nominal(biz.initial_investment))}",
                       f"For {biz.ownership_pct:.0%} ownership")
    if biz and year == biz.sale_year:
        yield Decision("once", "business_sale", "Sell your share of the business")

    if y.snap.annual_wedding_spend:
        yield Decision("once", "wedding", f"Child's wedding: spend {_about(y.snap.annual_wedding_spend)} from the wedding fund")

    rp = plan.retirement
    if state.num_pets and y.age is not None and y.age + 1 == plan.lifestyle.pets_until_age:
        yield Decision("once", "pets", "Last year with pets",
                       deadline=y.by_dec_31("The plan has no pet costs from next year on."))
    if not rp:
        return
    if rp.auto_retire and y.age == rp.retirement_age:
        yield Decision("once", "retire", f"Retire at {rp.retirement_age}")
        if state.pension_rolled:
            yield Decision("once", "pension_rollover",
                           f"Roll your pension ({_about(state.pension_rolled)}) into your 401(k) or an IRA",
                           "Ask for a direct rollover. If the money is paid to you instead, you have 60 days to deposit it")
    yield from _person_milestones(y, partner=False)
    if state.is_married:
        yield from _person_milestones(y, partner=True)


# ---------------------------------------------------------------------------
# Yearly commitments
# ---------------------------------------------------------------------------

def _yearly(y: _Year) -> Iterator[Decision]:
    plan, state, snap, inv = y.plan, y.state, y.snap, y.state.investments
    hsa, k401, partner_k401, r529, match = y.engine._contributions(state, snap.year)
    paycheck = y.by_dec_31("401(k) contributions come out of this year's paychecks.")
    if k401:
        share, low = k401 / state.income_primary, k401 < inv.min_401k_pct * state.income_primary - 1
        yield Decision("yearly", "401k", f"Contribute {_usd(k401)} to your 401(k)",
                       f"{share:.1%} of your pay" + (f", below your {inv.min_401k_pct:.0%} minimum" if low else "")
                       + (f". Your employer adds {_usd(match)}" if match else ""), paycheck)
    if partner_k401:
        yield Decision("yearly", "401k_partner", f"Contribute {_usd(partner_k401)} to your partner's 401(k)",
                       f"{partner_k401 / state.income_partner:.1%} of their pay", paycheck)
    if hsa:
        yield Decision("yearly", "hsa", f"Contribute {_usd(hsa)} to your HSA",
                       deadline=y.by_tax_day("Last day for it to count toward this tax year. "
                                             "Contributing through payroll by December 31 also avoids payroll tax."))
    if snap.annual_roth_contribution:
        how = "through the backdoor" if plan.strategies.use_backdoor_roth else "directly"
        yield Decision("yearly", "roth_ira", f"Contribute {_usd(snap.annual_roth_contribution)} to a Roth IRA {how}",
                       deadline=y.by_tax_day("Last day for it to count toward this tax year."))
    if r529 and state.num_children:
        yield Decision("yearly", "529", f"Contribute {_usd(r529 * state.num_children)} to 529 plans",
                       f"{_usd(r529)} per child",
                       y.by_dec_31("Counts toward this year's state deduction. Some states allow until April 15.")
                       if plan.strategies.use_529_state_deduction else None)
    biz = plan.business
    if biz and biz.start_year <= snap.year < (biz.sale_year or snap.year + 1):
        for key, label, v in (("solo_401k", "solo 401(k)", biz.solo_401k_contribution),
                              ("sep_ira", "SEP-IRA", biz.sep_ira_contribution)):
            if v:
                yield Decision("yearly", key, f"Contribute up to {_usd(v)} to your {label}")
    if inv.annual_brokerage_contribution:
        yield Decision("yearly", "brokerage", f"Invest {_usd(inv.annual_brokerage_contribution)} in your brokerage")
    if snap.annual_wedding_save:
        yield Decision("yearly", "wedding_fund", f"Set aside {_usd(snap.annual_wedding_save)} for your children's weddings")
    surplus = snap.annual_breathing_room - max(0.0, snap.cash_buffer - state.cash_buffer)
    if surplus > 0 and inv.auto_invest_surplus:
        yield Decision("yearly", "surplus", f"Invest {_about(surplus)} of leftover cash in your brokerage", "Estimate")

    if state.rmd:
        yield Decision("yearly", "rmd", f"Take your required 401(k)/IRA withdrawal of {_about(state.rmd)}", "Estimate",
                       y.by_dec_31("The IRS charges a penalty on any part you don't take."))
    if state.roth_conversion:
        yield Decision("yearly", "roth_conversion", f"Convert {_about(state.roth_conversion)} from your 401(k)/IRA to Roth",
                       "Estimate", y.by_dec_31("A conversion counts in the year you make it."))
    for key, account, v in (
            ("withdraw_brokerage", "brokerage", snap.annual_brokerage_withdrawal),
            ("withdraw_401k", "401(k)/IRA", snap.annual_retirement_withdrawal - state.rmd),
            ("withdraw_roth", "Roth IRA", snap.annual_roth_withdrawal)):
        if v > 1:
            yield Decision("yearly", key, f"Draw {_about(v)} from your {account} to cover spending", "Estimate")


# ---------------------------------------------------------------------------
# Spending limits
# ---------------------------------------------------------------------------

def _limits(y: _Year) -> Iterator[Decision]:
    plan, state, snap, lif = y.plan, y.state, y.snap, y.state.lifestyle
    smile = plan.retirement.discretionary_spending_factor(y.age) if plan.retirement else 1.0
    has_pets = lif.pets_until_age is None or y.age is None or y.age < lif.pets_until_age
    ages = [snap.year - born for born in state.child_birth_years]
    childcare = (sum(lif.childcare_profile.monthly_cost_at_age(a) for a in ages) if lif.childcare_profile and ages
                 else state.num_children * lif.monthly_childcare)
    vacation = state.vacation_override if state.vacation_override is not None else y.nominal(lif.annual_vacation)
    for key, label, amount, per in (
            ("rent", "Rent", state.monthly_rent if state.is_renting else 0, "month"),
            ("vacation", "Vacation", vacation * smile, "year"),
            ("other", "Other recurring spending", y.nominal(lif.monthly_other_recurring) * smile, "month"),
            ("pet_costs", "Pets", y.nominal(state.num_pets * lif.annual_pet_cost) * smile * has_pets, "year"),
            ("childcare", "Childcare", y.nominal(childcare), "month"),
            ("college", "College", snap.annual_college_cost, "year"),
            ("medical", "Medical", snap.annual_medical_oop, "year"),
            ("parent_care", "Parent care", snap.annual_parent_care_cost, "year"),
            ("car_costs", "Car insurance, fuel and upkeep", snap.annual_car_operating_cost, "year")):
        if amount:
            yield Decision("limit", key, f"{label}: {_usd(amount)} a {per}")


# ---------------------------------------------------------------------------
# Failsafes
# ---------------------------------------------------------------------------

def _condition_text(c: FailsafeCondition, y: _Year) -> str:
    if c.metric == "medical_burden_ratio":
        return f"future medical bills are {c.comparator} {c.threshold:.0%} of your net worth"
    amount = y.nominal(c.threshold) if c.present_value else c.threshold
    return f"your {c.metric.replace('_', ' ')} is {c.comparator} {_usd(amount)}"


def _action_text(a: FailsafeAction, y: _Year) -> str:
    parts = _filled((("your partner earns {} a year", a.partner_income), ("you earn {} a year", a.primary_income),
                     ("bring in {}", a.one_time_income or None), ("spend {}", a.one_time_expense or None),
                     ("cut vacation to {}", a.annual_vacation)), y.nominal(1) if a.present_value else 1)
    if a.suspend_retirement_contributions:
        parts.append("pause 401(k) contributions")
    if a.medical_cost_multiplier is not None:
        parts.append(f"bring medical costs down to {a.medical_cost_multiplier:.0%}")
    return " and ".join(parts)


def _watch(y: _Year) -> Iterator[Decision]:
    for fs in y.plan.failsafes:
        active = [c for c in fs.conditions if c.start_year <= y.snap.year <= (c.end_year or y.snap.year)]
        if not active or (fs.match == "all" and len(active) < len(fs.conditions)):
            continue
        test = (" and " if fs.match == "all" else " or ").join(_condition_text(c, y) for c in active)
        timing = ([f"starting {fs.delay_years} year(s) later"] if fs.delay_years else []) + (
            [f"for {fs.duration_years} year(s)"] if fs.duration_years else ["for good"])
        yield Decision("watch", fs.name, fs.name[:1].upper() + fs.name[1:],
                       f"If {test}: {_action_text(fs.action, y)}, {' '.join(timing)}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _takes(d: Decision, own: Optional[Deadline]) -> bool:
    """Whether your own deadline is for this decision: any year of a yearly one, else the same year."""
    return own is not None and (d.kind == "yearly" or own.date.year == d.year)


def _with_deadline(d: Decision, custom: dict[str, Deadline]) -> Decision:
    """The decision with your own deadline, if any, in place of the built-in one."""
    own = custom.get(d.key)
    return replace(d, deadline=replace(own, date=_day(d.year, own.date.month, own.date.day))) if _takes(d, own) else d


def _decisions_from(plan: FinancialPlan, first_year: int) -> list[Decision]:
    """Decisions from ``first_year`` to the end of the projection, as seen on that year's January 1."""
    rp = plan.retirement
    if rp and plan.birthday:
        partner = plan.partner_birthday
        rp = replace(rp, current_age=first_year - plan.birthday.year,
                     partner_current_age=first_year - partner.year if partner else None)
    resolved = resolve_plan(replace(plan, retirement=rp), date(first_year, 1, 1))
    engine = ProjectionEngine(resolved)
    owned, kid_cars, out = not engine._initial_state().is_renting, 0, []
    for state, snap in engine.iter_years():
        y = _Year(engine, resolved, state, snap, first_year + snap.year - 1, owned, kid_cars)
        seen: dict[str, int] = {}
        for group in (_once, _yearly, _limits, _watch):
            for d in group(y):
                seen[d.key] = seen.get(d.key, 0) + 1
                key = d.key if seen[d.key] == 1 else f"{d.key} ({seen[d.key]})"   # same name twice in a year
                out.append(_with_deadline(replace(d, key=key, year=y.calendar), plan.deadlines))
        owned, kid_cars = not state.is_renting, len(state.kid_car_loans)
    return out


def plan_decisions(plan: FinancialPlan, today: Optional[date] = None) -> list[Decision]:
    """Every decision in the plan. A locked plan includes the years since its reference year."""
    this_year = (today or date.today()).year
    first = plan.reference_year if plan.lock_to_reference else this_year
    past = [d for d in _decisions_from(plan, first) if d.year < this_year] if first < this_year else []
    return past + _decisions_from(plan, this_year)


def _own_task(line: str, year: int) -> Decision:
    day, _, title = line.partition(" ")
    try:
        deadline = Deadline(date.fromisoformat(day if title else ""))
    except ValueError:      # no date in front
        deadline, title = None, line
    return Decision("task", f"task: {title}", title, deadline=deadline, year=year)


def own_tasks(saved: dict) -> list[Decision]:
    """The tasks typed under each "<year> tasks" entry: one per line, with an optional YYYY-MM-DD in front."""
    tasks = [_own_task(line.strip(), int(entry[:4])) for entry, text in saved.items()
             if re.fullmatch(r"\d{4} tasks", str(entry)) for line in text.splitlines() if line.strip()]
    return list({t.id: t for t in tasks}.values())      # a repeated line counts once


def carried_over(decisions: list[Decision], done, today: date) -> list[Decision]:
    """Unfinished items from earlier years: one-time ones, your own, and yearly ones still before their deadline."""
    return [d for d in decisions if d.year < today.year and d.id not in done
            and (d.kind in ("once", "task") or (d.kind == "yearly" and d.deadline and not d.is_overdue(today)))]


def unused_deadlines(plan: FinancialPlan, decisions: list[Decision]) -> list[str]:
    """Keys in the YAML's ``deadlines:`` that match no decision, e.g. a typo or the wrong year."""
    used = {d.key for d in decisions if _takes(d, plan.deadlines.get(d.key))}
    return [key for key in plan.deadlines if key not in used]
