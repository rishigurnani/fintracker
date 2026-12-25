"""Tests for the "Sensitivity" ranking and its tab."""
from dataclasses import replace
from datetime import date

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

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
    care = _by_name(rows, "annual_parent_care_cost")
    assert care["now"] == 0 and care["options"] == (0, 30000)
    assert (state["kind"], care["kind"]) == ("You decide", "Estimate")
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
