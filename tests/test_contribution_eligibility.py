"""You can only contribute what you earned from work, and nothing to an HSA once on Medicare."""
import pytest

from fintracker.models import (
    BusinessProfile, FilingStatus, IncomeProfile, RetirementProfile, State, StrategyToggles, TimelineEvent,
)
from fintracker.projections import ProjectionEngine
from tests.builders import investments, make_plan


def _run(events=(), spouse=0, **kw):
    return ProjectionEngine(make_plan(**{
        "income": IncomeProfile(120_000, FilingStatus.MARRIED_FILING_JOINTLY, State.TEXAS, spouse_gross_annual_income=spouse),
        "investments": investments(current_liquid_cash=500_000, annual_401k_contribution=10_000, annual_hsa_contribution=3_000,
                                   partner_annual_401k_contribution=5_000, annual_roth_ira_contribution=7_000),
        "strategies": StrategyToggles(use_backdoor_roth=True), "timeline_events": list(events), "projection_years": 4,
        **kw})).run_deterministic()


@pytest.mark.parametrize("pay, k401, roth", [(0, 0, 0), (4_000, 4_000, 4_000), (50_000, 10_000, 7_000)])
def test_contributions_never_exceed_pay(pay, k401, roth):
    s = _run([TimelineEvent(2, "New pay", income_change=pay)])[1]
    assert (s.annual_retirement_contributions, s.annual_roth_contribution) == (k401, roth)


def test_career_break_pauses_your_401k_but_partners_pay_still_allows_roth():
    snaps = _run([TimelineEvent(2, "Break", stop_working=True),
                  TimelineEvent(3, "Back", resume_working=True, income_change=120_000)], spouse=60_000)
    assert [s.annual_retirement_contributions for s in snaps[:3]] == [15_000, 5_000, 15_000]
    assert snaps[1].annual_roth_contribution == 7_000


def test_business_profit_counts_as_earned_income_for_roth():
    s = _run([TimelineEvent(1, "Quit", stop_working=True)], business=BusinessProfile(annual_revenue=100_000, expense_ratio=0.5))[0]
    assert s.annual_roth_contribution == 7_000


def test_hsa_stops_at_medicare_age_not_at_retirement():
    snaps = _run(retirement=RetirementProfile(current_age=62, retirement_age=63))
    assert [s.annual_hsa_contributions for s in snaps] == [3_000, 3_000, 3_000, 0]
    assert [s.annual_retirement_contributions for s in snaps] == [10_000, 0, 0, 0]
