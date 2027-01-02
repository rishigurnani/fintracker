"""Tests for the "Sensitivity" ranking and its tab."""
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from fintracker import config, sensitivity
from fintracker.config import _dict_to_plan, _plan_to_dict, load_plan
from fintracker.models import TimelineEvent
from fintracker.projections import ProjectionEngine
from fintracker.sensitivity import _years, rank_inputs
from fintracker.timeline import resolve_plan

MARKET = "investments: annual_market_return"


@pytest.fixture(scope="module")
def plan():
    return load_plan("config/sample.yaml")


@pytest.fixture(scope="module")
def rows(plan):
    return rank_inputs(plan)


def _by_name(rows, name):
    return next(r for r in rows if r["name"] == name)


def test_biggest_swing_comes_first(rows):
    swings = [r["swing"] for r in rows]
    assert swings == sorted(swings, reverse=True) and swings[-1] >= 1


def test_swing_is_the_gap_in_final_net_worth_in_todays_dollars(plan, rows):
    def final(rate):
        p = replace(plan, investments=replace(plan.investments, annual_market_return=rate))
        last = ProjectionEngine(resolve_plan(p)).run_deterministic()[-1]
        return last.net_worth / last.cumulative_inflation
    assert _by_name(rows, "annual_market_return")["swing"] == pytest.approx(final(0.10) - final(0.07))


def test_ranking_leaves_the_plan_alone(plan):
    before = _plan_to_dict(plan)
    rank_inputs(plan)
    assert _plan_to_dict(plan) == before


def test_choices_zeros_and_kinds(rows):
    state = _by_name(rows, "state")
    assert not state["editable"] and len(state["options"]) == 10
    assert _by_name(rows, "auto_invest_surplus")["options"] == (True, False)
    disability = _by_name(rows, "annual_disability_insurance_premium")
    assert disability["now"] == 0 and disability["options"] == (0, 3000)
    assert (state["kind"], disability["kind"]) == ("You decide", "Estimate")
    assert not {"filing_status", "current_brokerage_balance"} & {r["name"] for r in rows}


def test_your_range_wins_and_survives_save_and_load(plan):
    mine = _dict_to_plan(_plan_to_dict(replace(plan, ranges={MARKET: [0.01, 0.12]})))
    assert mine.ranges == {MARKET: [0.01, 0.12]}
    assert _by_name(rank_inputs(mine), "annual_market_return")["options"] == [0.01, 0.12]


def test_event_timing_stays_in_the_future_and_in_order(plan):
    events = _plan_to_dict(replace(plan, timeline_events=[
        TimelineEvent(year=1, description="", marriage=True), TimelineEvent(year=3, description="", new_child=True),
        TimelineEvent(year=5, description="", partner_stop_working=True), TimelineEvent(year=7, description="", partner_resume_working=True),
        TimelineEvent(year=6, description="", stop_working=True)]))["timeline_events"]
    assert [_years(e, events, 2) for e in events] == [
        [], [2, 3, 4, 5], [3, 4, 5, 6], [6, 7, 8, 9], [4, 5, 6, 7, 8]]


def test_locked_plan_does_not_move_events_into_the_past(plan):
    year = date.today().year
    p = replace(plan, lock_to_reference=True, reference_year=year - 3,
                timeline_events=[TimelineEvent(year=5, description="Baby", new_child=True)])
    assert _by_name(rank_inputs(p), "year")["options"] == [5, 6, 7]


def test_editing_a_low_in_the_tab_saves_it_to_the_plan(monkeypatch, rows):
    real, shown = st.data_editor, []

    def edit_once(table, **kw):
        real(table, **kw)
        shown.append(table)
        edited = table.copy()
        if len(shown) == 1:
            edited.loc[edited["Input"] == "Investments: Annual market return (%)", "Low"] = 1.0
        return edited
    monkeypatch.setattr(st, "data_editor", edit_once)
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.session_state["loaded_plan"] = load_plan("config/sample.yaml")
    at.session_state["dashboard_tab"] = "⚖️ Sensitivity"
    at.run()
    assert not at.exception
    assert at.session_state["loaded_plan"].ranges == {MARKET: [0.01, 0.10]}
    assert len(shown) == 2 and len(shown[0]) == len(rows)


def _declared() -> set:
    return {*sensitivity._RANGES, *sensitivity._NEAR, *sensitivity._CHOICES, *sensitivity._FACTS}


def test_every_setting_says_how_to_test_it(plan):
    """Failing? Add the new setting to one of the tables in sensitivity.py."""
    automatic = {"_EVENT_SPEC", "_FAILSAFE_SPEC", "_FAILSAFE_COND_SPEC", "_FAILSAFE_ACTION_SPEC"}   # 20% either side
    for table, spec in vars(config).items():
        if table.endswith("_SPEC") and table not in automatic:
            missing = [name for name, cast, *_ in spec if cast is not bool and name not in _declared() and not name.startswith("current_")]
            assert not missing, f"{table}: {missing}"
    tables = [sensitivity._RANGES, sensitivity._NEAR, sensitivity._CHOICES, sensitivity._FACTS]
    assert sum(map(len, tables)) == len(_declared())                       # no setting is in two tables
    assert all(value for value in sensitivity._NEAR.values())
    outside_specs = [n for path, n, v in sensitivity._inputs(_plan_to_dict(plan)) if path[:1] != ("timeline_events",)
                     and not isinstance(v, (bool, list))]                  # e.g. the employer match
    assert {"annual_cap", *outside_specs} <= _declared()


def test_every_on_off_event_is_tried_or_ruled_out():
    """Failing? Add the new event to _WHAT_IFS or _FACTS in sensitivity.py."""
    endings = {name for _, _, _, *ending in sensitivity._WHAT_IFS.values() for name in ending[1:]}
    flags = {name for name, cast, *_ in config._EVENT_SPEC if cast is bool}
    assert flags <= {*sensitivity._WHAT_IFS, *endings, *sensitivity._FACTS}


def test_life_events_you_have_not_planned_are_ranked(plan, rows):
    job = _by_name(rows, "stop_working")
    assert job["where"].startswith("What if you lose your job") and (job["worst"], job["best"]) == (True, False)
    care = _by_name(rows, "annual_parent_care_cost")        # matters only along with a start event
    assert care["where"].startswith("What if a parent needs care for 5 years") and care["options"] == (0, 30000)
    planned = replace(plan, timeline_events=[*plan.timeline_events, TimelineEvent(year=9, description="Care", start_parent_care=True)])
    assert _by_name(rank_inputs(planned), "annual_parent_care_cost")["where"] == "lifestyle"


def test_going_back_to_work_restores_the_pay_an_event_set(plan):
    saved = _plan_to_dict(replace(plan, timeline_events=[TimelineEvent(year=3, description="Raise", income_change=300_000.0)]))
    lost, back = dict(sensitivity._what_ifs(saved, 1, 30))["stop_working"]
    assert (lost["year"], back["year"], back["income_change"]) == (11, 12, 300_000)


def test_your_range_for_a_what_if_wins(plan, rows):
    care = _by_name(rows, "annual_parent_care_cost")
    mine = replace(plan, ranges={f"{care['where']}: annual_parent_care_cost": [0, 60_000]})
    assert _by_name(rank_inputs(mine), "annual_parent_care_cost")["swing"] > care["swing"]


def test_editing_a_range_re_runs_only_its_own_row(plan):
    rank_inputs(plan)
    before = sensitivity._final_net_worth.cache_info().misses
    rank_inputs(replace(plan, ranges={MARKET: [0.01, 0.12]}))
    assert sensitivity._final_net_worth.cache_info().misses - before == 2


@pytest.mark.parametrize("path", sorted(Path(__file__).parent.parent.glob("config/*.yaml")), ids=lambda p: p.stem)
def test_tab_loads_within_5_seconds(path):
    """The whole app, re-run after a change to the plan. A busy computer gets two more tries."""
    try:
        plan = load_plan(str(path))
    except (ValueError, KeyError, TypeError):
        pytest.skip("not a current plan")
    seconds = []
    while len(seconds) < 3 and (not seconds or min(seconds) > 5):
        sensitivity._final_net_worth.cache_clear()
        at = AppTest.from_file("../app.py", default_timeout=60)
        at.session_state["loaded_plan"], at.session_state["dashboard_tab"] = plan, "⚖️ Sensitivity"
        start = time.perf_counter()
        at.run()
        seconds.append(time.perf_counter() - start)
        assert not at.exception
    print(f"{path.name}: {min(seconds):.2f} s")
    assert min(seconds) <= 5, seconds
