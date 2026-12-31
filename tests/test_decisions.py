"""The planner's yearly decision list and its page."""
import pathlib
from datetime import date

import pytest
import yaml

from fintracker.config import _dict_to_plan, _plan_to_dict
from fintracker.decisions import _medicare_deadline, carried_over, own_tasks, plan_decisions, unused_deadlines
from fintracker.models import (
    CarProfile, Deadline, Failsafe, FailsafeAction, FailsafeCondition, LifestyleProfile, RetirementProfile, State, TimelineEvent,
)
from tests.builders import home, investments, make_plan

ROOT = pathlib.Path(__file__).resolve().parent.parent
IN_2026, IN_2027 = date(2026, 6, 1), date(2027, 2, 1)


def _plan(**kw):
    return make_plan(**{
        "investments": investments(current_liquid_cash=500_000, annual_401k_contribution=10_000,
                                   annual_inflation_rate=0.03, current_pension_balance=50_000),
        "timeline_events": [TimelineEvent(2, "Wed", marriage=True, extra_one_time_expense=1_000)],
        "car": CarProfile(car_price=20_000, next_purchase_years=[2]),
        "retirement": RetirementProfile(current_age=60, retirement_age=65),
        "birthday": date(1966, 5, 24), "reference_year": 2026, "lock_to_reference": True, **kw})


def _by_id(plan, today=IN_2026):
    return {d.id: d for d in plan_decisions(plan, today)}


def test_events_purchases_and_contributions_land_in_their_calendar_year():
    found = _by_id(_plan())
    assert found["2027/Wed"].detail == "Spend at most $1,030"
    assert found["2027/Wed"].deadline.date == date(2027, 12, 31)      # legal date for marriage
    assert [i for i in found if "beneficiaries" in i] == ["2027/beneficiaries"]
    assert "$20,600" in found["2027/car_1"].title and "2026/car_1" not in found
    assert found["2026/401k"].deadline.date == date(2026, 12, 31)


def test_401k_share_of_pay_shows_as_dollars_and_an_event_as_a_percentage():
    plan = _plan(investments=investments(annual_401k_contribution=0.06), timeline_events=[
        TimelineEvent(2, "Save more", amounts={"annual_401k_contribution": 0.075, "partner_annual_401k_contribution": 0.0})])
    found = _by_id(plan)
    assert found["2026/401k"].title == f"Contribute ${plan.income.gross_annual_income * 0.06:,.0f} to your 401(k)"
    assert found["2026/401k"].detail.startswith("6.0% of your pay")
    assert found["2027/Save more"].detail == (
        "Set annual 401k contribution to 7.5% of pay. Set partner annual 401k contribution to $0")


def test_partner_401k_shows_only_in_years_they_work():
    found = _by_id(_plan(
        investments=investments(partner_annual_401k_contribution=0.06),
        timeline_events=[TimelineEvent(2, "Starts", partner_income_change=100_000),
                         TimelineEvent(3, "Stops", partner_stop_working=True)]))
    assert found["2027/401k_partner"].detail == "6.0% of their pay"
    assert "2026/401k_partner" not in found and "2028/401k_partner" not in found


def test_homestead_exemption_is_due_the_april_after_a_georgia_home_purchase():
    plan = _plan(timeline_events=[TimelineEvent(2, "Buy", buy="Next home", move_to="Next home")], properties=[home(300_000, 60_000, 0.065, name="Next home")])
    plan.income.state = State.GEORGIA
    for today in (IN_2026, date(2028, 2, 1)):       # also once the purchase is in the past
        found = _by_id(plan, today)
        assert found["2028/homestead"].deadline.date == date(2028, 4, 1)
        assert "2027/homestead" not in found and "2029/homestead" not in found
    plan.income.state = State.TEXAS
    assert "2028/homestead" not in _by_id(plan)


def test_retirement_rolls_the_pension_and_ends_401k_contributions():
    found = _by_id(_plan())
    assert {"2031/retire", "2031/pension_rollover", "2031/medicare", "2030/401k"} <= found.keys()
    assert "2031/401k" not in found


def test_pets_must_be_gone_before_the_cutoff_year():
    found = _by_id(_plan(lifestyle=LifestyleProfile(num_pets=1, annual_pet_cost=1_000, pets_until_age=63)))
    assert found["2028/pets"].deadline.date == date(2028, 12, 31)
    assert "2028/pet_costs" in found and "2029/pet_costs" not in found


def test_medical_limit_scales_with_healthcare_inflation_and_marriage():
    plan = _plan(lifestyle=LifestyleProfile(annual_medical_oop=3_000, medical_auto_scale=True, medical_spouse_multiplier=1.8),
                 investments=investments(annual_healthcare_inflation_rate=0.04))
    found = _by_id(plan)
    assert found["2026/medical"].title == "Medical: $3,000 a year"
    assert found["2027/medical"].title == "Medical: $5,616 a year"      # 3,000 x 1.8 x 1.04


def test_failsafe_shows_only_in_its_window():
    fs = Failsafe("trim", [FailsafeCondition("brokerage_balance", "below", 1_000, start_year=2, end_year=3)],
                  FailsafeAction(annual_vacation=500))
    years = [d.year for d in plan_decisions(_plan(failsafes=[fs]), IN_2026) if d.kind == "watch"]
    assert years == [2027, 2028]


def test_same_event_name_twice_in_a_year_gets_two_ids():
    ids = [d.id for d in plan_decisions(_plan(timeline_events=[TimelineEvent(2, "Trip"), TimelineEvent(2, "Trip")]), IN_2026)]
    assert len(ids) == len(set(ids)) and "2027/Trip (2)" in ids


def test_unticked_items_carry_over_but_past_commitments_do_not():
    plan = _plan(timeline_events=[TimelineEvent(1, "Move"), TimelineEvent(1, "Sell")])
    decisions = plan_decisions(plan, IN_2027)
    left = carried_over(decisions, {"2026/Sell": IN_2026}, IN_2027)
    assert [d.id for d in left] == ["2026/Move"] and left[0].is_overdue(IN_2027)
    assert "2027/car_1" in {d.id for d in decisions}                  # same id as seen from 2026


def test_last_years_hsa_stays_open_until_tax_day():
    plan = _plan(investments=investments(annual_hsa_contribution=3_000), strategies=_dict_to_plan({}).strategies)
    decisions = plan_decisions(plan, IN_2027)
    assert "2026/hsa" in {d.id for d in carried_over(decisions, {}, IN_2027)}
    assert "2026/hsa" not in {d.id for d in carried_over(decisions, {}, date(2027, 4, 16))}


def test_own_deadlines_round_trip_apply_and_report_mistakes():
    plan = _plan(deadlines={"car_1": Deadline(date(2027, 6, 30), "Lease ends"), "401k": Deadline(date(2026, 3, 1)),
                            "retire": Deadline(date(2030, 1, 1))})     # retires in 2031
    assert _dict_to_plan(yaml.safe_load(yaml.safe_dump(_plan_to_dict(plan)))).deadlines == plan.deadlines
    found = _by_id(plan)
    assert found["2027/car_1"].deadline == plan.deadlines["car_1"]
    assert found["2029/401k"].deadline.date == date(2029, 3, 1)
    assert unused_deadlines(plan, list(found.values())) == ["retire"]


@pytest.mark.parametrize("born, closes", [(date(1996, 5, 24), date(2061, 8, 31)), (date(1996, 11, 24), date(2062, 2, 28)),
                                          (date(1996, 5, 1), date(2061, 7, 31)), (date(1996, 9, 2), date(2061, 12, 31))])
def test_medicare_window_closes_three_months_after_the_birthday_month(born, closes):
    assert _medicare_deadline(born).date == closes


def test_own_tasks_read_dates_skip_blanks_and_repeats():
    saved = {"2026 tasks": "2026-05-01 Call HR\n\n  Buy desk \nBuy desk\n2026-13-45 Odd date\n2026-05-01",
             "2026/Plan tasks": IN_2026, 2026: "a comment"}
    tasks = {t.title: t.deadline and t.deadline.date for t in own_tasks(saved)}
    assert tasks == {"Call HR": date(2026, 5, 1), "Buy desk": None, "2026-13-45 Odd date": None, "2026-05-01": None}


def test_unfinished_own_tasks_carry_over_even_from_before_the_plan():
    tasks = own_tasks({"2020 tasks": "Old one", "2026 tasks": "2026-05-01 Call HR\nDone one", "2027 tasks": "New"})
    left = carried_over(tasks, {"2026/task: Done one": IN_2026}, IN_2027)
    assert [t.title for t in left] == ["Old one", "Call HR"] and all(t.is_overdue(IN_2027) for t in left)


def _planner_page(tmp_path, plan):
    from streamlit.testing.v1 import AppTest
    (tmp_path / "personal.yaml").write_text(yaml.safe_dump(_plan_to_dict(plan)))
    return AppTest.from_string(f"""
import pathlib, sys
sys.path.insert(0, {ROOT.as_posix()!r})
import planner
planner.CONFIG = pathlib.Path({tmp_path.as_posix()!r})
planner.main()
""", default_timeout=60).run()


def test_page_adds_ticks_edits_and_deletes_own_tasks(tmp_path):
    pytest.importorskip("streamlit")
    year = date.today().year
    (tmp_path / "personal_done.yaml").write_text(f"{year - 5} tasks: Old one\n")
    at = _planner_page(tmp_path, _plan(reference_year=year))
    box = f"tasks_{year}"
    assert at.selectbox[0].value == year and at.checkbox(key=f"done_{year - 5}/task: Old one").label == f"Old one ({year - 5})"
    at.text_area(key=box).input(f"{year}-12-31 Pay $5\nCall HR").run()
    at.checkbox(key=f"done_{year}/task: Call HR").check().run()
    assert at.checkbox(key=f"done_{year}/task: Call HR").value and not at.exception
    assert any(c.value.startswith("1 of ") for c in at.caption)
    at.text_area(key=box).input("Call HR").run()
    assert not [c for c in at.checkbox if "Pay" in c.label] and at.checkbox(key=f"done_{year}/task: Call HR").value
    at.text_area(key=box).input("").run()
    assert not [c for c in at.checkbox if "Call HR" in c.label] and not at.exception


def test_page_moves_between_years_and_remembers_ticks_and_comments(tmp_path):
    pytest.importorskip("streamlit")
    year = date.today().year
    plan = _plan(reference_year=year, timeline_events=[TimelineEvent(2, "Wed", marriage=True)])
    at = _planner_page(tmp_path, plan)
    assert not at.exception and at.selectbox[0].value == year
    at.button[1].click().run()
    assert at.selectbox[0].value == year + 1
    at.checkbox(key=f"done_{year + 1}/Wed").check().run()
    assert list(yaml.safe_load((tmp_path / "personal_done.yaml").read_text())) == [f"{year + 1}/Wed"]
    at.checkbox(key=f"done_{year + 1}/car_costs").check().run()       # a "Stay under" item
    at.text_area[0].input("Ask about rates: 5%\nThen decide").run()
    at.button[0].click().run()
    assert at.text_area[0].value == ""                                # each year has its own
    at.button[1].click().run()
    assert at.checkbox(key=f"done_{year + 1}/Wed").value and at.checkbox(key=f"done_{year + 1}/car_costs").value
    assert at.text_area[0].value == "Ask about rates: 5%\nThen decide" and not at.exception
    at.text_area[0].input("").run()
    assert set(yaml.safe_load((tmp_path / "personal_done.yaml").read_text())) == {f"{year + 1}/Wed", f"{year + 1}/car_costs"}
