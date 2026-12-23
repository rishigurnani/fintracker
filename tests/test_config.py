"""Tests for YAML config serialization/deserialization."""
import dataclasses
import os
import tempfile
from datetime import date

import pytest

from fintracker.models import (
    Deadline, FilingStatus, State, StrategyToggles, TimelineEvent, CarProfile, KidCarProfile,
)
from fintracker.config import save_plan, load_plan, load_plan_or_sample, _default_plan


class TestConfigRoundTrip:

    def _round_trip(self, plan):
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False, mode="w") as f:
            path = f.name
        try:
            save_plan(plan, path)
            return load_plan(path)
        finally:
            os.unlink(path)

    def test_default_plan_round_trips(self):
        plan = _default_plan()
        loaded = self._round_trip(plan)
        assert loaded.income.gross_annual_income == plan.income.gross_annual_income
        assert loaded.housing.home_price == plan.housing.home_price
        assert loaded.housing.interest_rate == plan.housing.interest_rate
        assert loaded.investments.annual_market_return == plan.investments.annual_market_return

    def test_filing_status_preserved(self):
        plan = _default_plan()
        plan.income.filing_status = FilingStatus.MARRIED_FILING_JOINTLY
        loaded = self._round_trip(plan)
        assert loaded.income.filing_status == FilingStatus.MARRIED_FILING_JOINTLY

    def test_state_preserved(self):
        plan = _default_plan()
        plan.income.state = State.CALIFORNIA
        loaded = self._round_trip(plan)
        assert loaded.income.state == State.CALIFORNIA

    def test_strategy_toggles_preserved(self):
        plan = _default_plan()
        plan.strategies = StrategyToggles(
            maximize_hsa=False,
            maximize_401k=True,
            use_529_state_deduction=True,
            use_roth_ladder=True,
            roth_conversion_annual_amount=15_000,
        )
        loaded = self._round_trip(plan)
        assert loaded.strategies.maximize_hsa is False
        assert loaded.strategies.maximize_401k is True
        assert loaded.strategies.use_529_state_deduction is True
        assert loaded.strategies.roth_conversion_annual_amount == 15_000.0

    def test_timeline_events_preserved(self):
        plan = _default_plan()
        plan.timeline_events = [
            TimelineEvent(year=2, description="Marry", marriage=True, extra_one_time_expense=20_000),
            TimelineEvent(year=3, description="Child", new_child=True),
        ]
        loaded = self._round_trip(plan)
        assert len(loaded.timeline_events) == 2
        assert loaded.timeline_events[0].year == 2
        assert loaded.timeline_events[0].marriage is True
        assert loaded.timeline_events[0].extra_one_time_expense == 20_000.0
        assert loaded.timeline_events[1].new_child is True

    def test_projection_years_preserved(self):
        plan = _default_plan()
        plan.projection_years = 25
        loaded = self._round_trip(plan)
        assert loaded.projection_years == 25

    def test_numeric_precision_maintained(self):
        plan = _default_plan()
        plan.income.gross_annual_income = 137_500.50
        loaded = self._round_trip(plan)
        assert loaded.income.gross_annual_income == pytest.approx(137_500.50, abs=0.01)

    def test_renting_plan_round_trips(self):
        plan = _default_plan()
        plan.housing.is_renting = True
        plan.housing.monthly_rent = 2_500
        loaded = self._round_trip(plan)
        assert loaded.housing.is_renting is True
        assert loaded.housing.monthly_rent == 2_500.0

    def test_kids_car_profile_round_trips(self):
        plan = _default_plan()
        plan.car = CarProfile(
            car_price=30_000, num_cars=2,
            kids_car=KidCarProfile(car_price=15_000, down_payment_pct=0.15, buy_at_age=22),
        )
        loaded = self._round_trip(plan)
        assert loaded.car.kids_car is not None
        assert loaded.car.kids_car.car_price == 15_000
        assert loaded.car.kids_car.down_payment_pct == 0.15
        assert loaded.car.kids_car.buy_at_age == 22


class TestLoadOrSample:

    def test_missing_file_returns_default(self):
        plan = load_plan_or_sample("/nonexistent/path/config.yaml")
        assert plan is not None
        assert plan.income.gross_annual_income > 0

    def test_load_plan_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_plan("/nonexistent/config.yaml")

    def test_sample_yaml_is_loadable(self):
        """The tracked sample.yaml must always be parseable."""
        import pathlib
        sample_path = pathlib.Path(__file__).parent.parent / "config" / "sample.yaml"
        if sample_path.exists():
            plan = load_plan(sample_path)
            assert plan.income.gross_annual_income > 0
            assert plan.projection_years > 0


def test_notes_round_trip_through_config(tmp_path):
    save_plan(dataclasses.replace(_default_plan(), notes="See https://example.com"), tmp_path / "n.yaml")
    assert load_plan(tmp_path / "n.yaml").notes == "See https://example.com"


def test_event_deadline_round_trips(tmp_path):
    wed = TimelineEvent(year=2, description="Wed", marriage=True, deadline=Deadline(date(2027, 12, 31), "Joint brackets"))
    plan = dataclasses.replace(_default_plan(), timeline_events=[wed, TimelineEvent(year=3, description="Kid")])
    save_plan(plan, tmp_path / "d.yaml")
    assert load_plan(tmp_path / "d.yaml").timeline_events == plan.timeline_events
