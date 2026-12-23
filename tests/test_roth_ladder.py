"""Roth ladder: 'fill_bracket' fills the chosen bracket from retirement until RMDs; 'pension' converts it in 5 slices."""
import dataclasses
from datetime import date

import pytest

from fintracker.config import load_plan, save_plan
from fintracker.models import FilingStatus
from fintracker.projections import ProjectionEngine
from fintracker.tax_engine import _federal_income_tax, ordinary_bracket_top
from tests.test_retirement_withdrawals import _ret_plan, _ORDER_CONVENTIONAL


def _plan(age, mode, years=1, pension=0.0):
    p = _ret_plan(current_age=age, retirement=2_000_000, brokerage=2_000_000, order=list(_ORDER_CONVENTIONAL), years=years)
    return dataclasses.replace(p, strategies=dataclasses.replace(p.strategies, use_roth_ladder=True, roth_ladder_mode=mode),
                               investments=dataclasses.replace(p.investments, current_pension_balance=pension, pension_interest_rate=0.0))


@pytest.mark.parametrize("age, conv", [(65, ordinary_bracket_top(0.24, FilingStatus.SINGLE)), (75, 0.0)])
def test_fill_bracket_converts_to_top_of_24pct_until_rmds(age, conv):
    s = ProjectionEngine(_plan(age, "fill_bracket")).run_deterministic()[0]
    rmd = 2_000_000 / 24.6 if age >= 75 else 0.0
    assert s.roth_ira_balance == pytest.approx(conv)
    assert s.retirement_balance == pytest.approx(2_000_000 - rmd - conv)
    assert s.annual_federal_tax == pytest.approx(_federal_income_tax(rmd + conv, FilingStatus.SINGLE, 0.0, 0.0, 1.0))


def test_pension_ladder_converts_rolled_pension_in_five_equal_slices():
    snaps = ProjectionEngine(_plan(64, "pension", years=8, pension=50_000)).run_deterministic()
    assert [round(s.roth_ira_balance) for s in snaps] == [0, 10_000, 20_000, 30_000, 40_000, 50_000, 50_000, 50_000]


def test_ladder_settings_round_trip_through_config(tmp_path):
    plan = _plan(65, "pension")
    plan = dataclasses.replace(plan, birthday=date(1960, 1, 1), strategies=dataclasses.replace(plan.strategies, roth_ladder_top_rate=0.32))
    save_plan(plan, tmp_path / "p.yaml")
    s = load_plan(tmp_path / "p.yaml").strategies
    assert (s.use_roth_ladder, s.roth_ladder_mode, s.roth_ladder_top_rate) == (True, "pension", 0.32)
