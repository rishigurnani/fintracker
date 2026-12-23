"""
Regression tests for the age-aware 401k elective-deferral limit.

The projection engine caps 401k contributions at the base limit ($23,000) for
people under 50 and the catch-up limit ($30,500) at 50+, using the primary's age
derived from the RetirementProfile.  When no RetirementProfile is configured the
age is unknown and the catch-up (most permissive) ceiling is used so age-agnostic
plans are unaffected.
"""
import pytest

from fintracker.constants import LIMIT_401K, LIMIT_401K_CATCHUP, limit_401k
from fintracker.models import (
    FilingStatus, State, IncomeProfile, RetirementProfile, StrategyToggles, TimelineEvent,
)
from fintracker.projections import ProjectionEngine
from tests.builders import make_plan, investments


def _retirement(current_age):
    return RetirementProfile(current_age=current_age, retirement_age=65,
                             desired_annual_income=80_000, years_in_retirement=30)


def _contribs(plan):
    return [s.annual_retirement_contributions for s in ProjectionEngine(plan).run_deterministic()]


# ── The pure limit helper ───────────────────────────────────────────────────

class TestLimit401kHelper:

    def test_under_50_uses_base_limit(self):
        assert limit_401k(35) == LIMIT_401K
        assert limit_401k(49) == LIMIT_401K

    def test_exactly_50_uses_catchup(self):
        assert limit_401k(50) == LIMIT_401K_CATCHUP

    def test_over_50_uses_catchup(self):
        assert limit_401k(65) == LIMIT_401K_CATCHUP

    def test_unknown_age_falls_back_to_catchup(self):
        """No age info → most permissive ceiling, so age-agnostic plans are unchanged."""
        assert limit_401k(None) == LIMIT_401K_CATCHUP


# ── Engine integration ──────────────────────────────────────────────────────

class TestAgeAware401kInProjection:

    def test_under_50_caps_stated_contribution_to_base(self):
        """A 35-year-old stating $40,000 is capped to the base limit."""
        plan = make_plan(
            investments=investments(current_liquid_cash=500_000,
                                    annual_401k_contribution=40_000),
            strategies=StrategyToggles(maximize_hsa=False, maximize_401k=True),
            retirement=_retirement(35),
            projection_years=3,
        )
        assert all(c == pytest.approx(LIMIT_401K, abs=1) for c in _contribs(plan))

    def test_over_50_allows_catchup_contribution(self):
        """A 55-year-old stating $40,000 gets the full catch-up limit."""
        plan = make_plan(
            investments=investments(current_liquid_cash=500_000,
                                    annual_401k_contribution=40_000),
            strategies=StrategyToggles(maximize_hsa=False, maximize_401k=True),
            retirement=_retirement(55),
            projection_years=3,
        )
        assert all(c == pytest.approx(LIMIT_401K_CATCHUP, abs=1) for c in _contribs(plan))

    def test_catchup_unlocks_the_year_the_primary_turns_50(self):
        """Crossing 50 mid-projection: base limit before, catch-up from age 50 on."""
        # current_age 48 → ages 48, 49, 50, 51, 52 across projection years 1..5
        plan = make_plan(
            investments=investments(current_liquid_cash=500_000,
                                    annual_401k_contribution=40_000),
            strategies=StrategyToggles(maximize_hsa=False, maximize_401k=True),
            retirement=_retirement(48),
            projection_years=5,
        )
        contribs = _contribs(plan)
        assert contribs[0] == pytest.approx(LIMIT_401K, abs=1)          # age 48
        assert contribs[1] == pytest.approx(LIMIT_401K, abs=1)          # age 49
        assert contribs[2] == pytest.approx(LIMIT_401K_CATCHUP, abs=1)  # age 50
        assert contribs[3] == pytest.approx(LIMIT_401K_CATCHUP, abs=1)  # age 51
        assert contribs[4] == pytest.approx(LIMIT_401K_CATCHUP, abs=1)  # age 52

    def test_no_retirement_profile_keeps_catchup_ceiling(self):
        """Backward compat: without a RetirementProfile the catch-up cap applies."""
        plan = make_plan(
            investments=investments(current_liquid_cash=500_000,
                                    annual_401k_contribution=40_000),
            strategies=StrategyToggles(maximize_hsa=False, maximize_401k=True),
            projection_years=2,
        )
        assert all(c == pytest.approx(LIMIT_401K_CATCHUP, abs=1) for c in _contribs(plan))

    def test_below_base_limit_is_never_raised(self):
        """A stated amount under the base limit is honored exactly, regardless of age."""
        plan = make_plan(
            investments=investments(current_liquid_cash=500_000,
                                    annual_401k_contribution=15_000),
            strategies=StrategyToggles(maximize_hsa=False, maximize_401k=True),
            retirement=_retirement(60),
            projection_years=2,
        )
        assert all(c == pytest.approx(15_000, abs=1) for c in _contribs(plan))

    def test_partner_without_a_birthday_uses_the_primary_age(self):
        """Partner 401k is capped by the primary's age when theirs is unknown."""
        plan = make_plan(
            income=IncomeProfile(120_000, FilingStatus.MARRIED_FILING_JOINTLY,
                                 State.TEXAS, spouse_gross_annual_income=120_000),
            investments=investments(current_liquid_cash=500_000,
                                    annual_401k_contribution=0,
                                    partner_annual_401k_contribution=40_000),
            strategies=StrategyToggles(maximize_hsa=False, maximize_401k=True),
            retirement=_retirement(35),   # under 50 → partner capped to base too
            projection_years=2,
        )
        # Only the partner contributes; total retirement contribution == base cap.
        assert all(c == pytest.approx(LIMIT_401K, abs=1) for c in _contribs(plan))

    def test_share_of_pay_rises_with_pay_up_to_the_limit_and_events_can_switch(self):
        """Up to 1 is a share of each person's own pay; an event can change it or go back to dollars."""
        plan = make_plan(
            income=IncomeProfile(100_000, FilingStatus.MARRIED_FILING_JOINTLY,
                                 State.TEXAS, spouse_gross_annual_income=50_000),
            investments=investments(current_liquid_cash=500_000, annual_salary_growth_rate=0.10,
                                    annual_401k_contribution=0.06, partner_annual_401k_contribution=0.10),
            retirement=_retirement(35), projection_years=5,
            timeline_events=[TimelineEvent(3, "Share", amounts={"annual_401k_contribution": 0.10}),
                             TimelineEvent(4, "Fixed", amounts={"annual_401k_contribution": 5_000.0}),
                             TimelineEvent(5, "All of it", amounts={"annual_401k_contribution": 1.0})])
        engine = ProjectionEngine(plan)
        for state, snap in engine.iter_years():
            _, mine, partner, *_ = engine._contributions(state, snap.year)
            pay = state.income_primary
            expected = {1: 0.06 * pay, 2: 0.06 * pay, 3: 0.10 * pay, 4: 5_000, 5: LIMIT_401K * engine._tax_f(state)}
            assert mine == pytest.approx(expected[snap.year])
            assert partner == pytest.approx(0.10 * state.income_partner)
            if snap.year == 2:
                assert mine > 6_000      # pay grew, so the contribution did too
