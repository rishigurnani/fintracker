"""Cash balance pension: credited rate + %-of-gross pay credit, rolls into the 401k at retirement."""
import pytest

from fintracker.config import load_plan, save_plan
from fintracker.models import RetirementProfile
from fintracker.projections import ProjectionEngine
from tests.builders import make_plan, investments

PENSION = dict(current_pension_balance=10_000, pension_pay_credit_pct=0.05, pension_interest_rate=0.05)


def _run(**kw):
    return ProjectionEngine(make_plan(projection_years=2, **kw)).run_deterministic()


def test_pension_accrues_and_counts_in_net_worth():
    base, snaps = _run(), _run(investments=investments(current_liquid_cash=500_000, **PENSION))
    # 10k × 1.05 + 5% × $120k gross; employer-funded, so cash flow is unchanged.
    assert snaps[0].pension_balance == pytest.approx(16_500)
    assert snaps[1].pension_balance == pytest.approx(16_500 * 1.05 + 6_000)
    assert snaps[0].net_worth - base[0].net_worth == pytest.approx(16_500)
    assert snaps[0].investable_assets - base[0].investable_assets == pytest.approx(16_500)


def test_pension_rolls_into_retirement_balance_at_retirement():
    snaps = _run(investments=investments(current_liquid_cash=500_000, **PENSION),
                 retirement=RetirementProfile(current_age=64, retirement_age=65,
                                              expected_post_retirement_return=0.0))
    assert (snaps[0].pension_balance, snaps[1].pension_balance) == (pytest.approx(16_500), 0.0)
    # Rolled in whole; any deficit draw this year comes out of the rolled balance.
    assert snaps[1].retirement_balance + snaps[1].annual_retirement_withdrawal == pytest.approx(16_500)


def test_pension_fields_round_trip_through_config(tmp_path):
    save_plan(make_plan(investments=investments(**PENSION)), tmp_path / "p.yaml")
    inv = load_plan(tmp_path / "p.yaml").investments
    assert (inv.current_pension_balance, inv.pension_pay_credit_pct, inv.pension_interest_rate) == (10_000, 0.05, 0.05)
