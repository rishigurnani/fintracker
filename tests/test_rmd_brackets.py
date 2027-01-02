"""RMDs from 73 or 75 (IRS Uniform Lifetime Table), with the RMD + taxable Social Security taxed in real brackets and in MAGI."""
import dataclasses

import pytest

from fintracker.constants import TAX_YEAR
from fintracker.models import FilingStatus
from fintracker.projections import ProjectionEngine
from fintracker.tax_engine import _federal_income_tax
from tests.test_retirement_withdrawals import _ret_plan, _ORDER_CONVENTIONAL

SS = 30_000


def _plan(age):
    p = _ret_plan(current_age=age, retirement=1_000_000, brokerage=1_000_000, order=list(_ORDER_CONVENTIONAL), years=1)
    return dataclasses.replace(p, retirement=dataclasses.replace(
        p.retirement, estimated_social_security_annual=SS, social_security_claim_age=67))


@pytest.mark.parametrize("age, rmd", [(72, 0.0), (73, 1_000_000 / 26.5), (75, 1_000_000 / 24.6)])
def test_rmd_starts_on_time_and_is_stacked_on_social_security_in_brackets(age, rmd):
    s = ProjectionEngine(_plan(age)).run_deterministic()[0]
    assert s.annual_retirement_withdrawal == pytest.approx(rmd)
    assert s.retirement_balance == pytest.approx(1_000_000 - rmd)
    assert s.annual_federal_tax == pytest.approx(
        _federal_income_tax(rmd + 0.85 * SS, FilingStatus.SINGLE, 0.0, 0.0, s.cumulative_inflation))


@pytest.mark.parametrize("birth_year, start", [(1951, 73), (1959, 73), (1960, 75), (1996, 75)])
def test_start_age_follows_birth_year(birth_year, start):
    assert ProjectionEngine(_plan(TAX_YEAR - birth_year))._rmd_start_age() == start


def _couple(theirs, ages=(65, 74), years=1, **inv):
    """$1M between you, ``theirs`` of it your partner's."""
    p = _ret_plan(current_age=ages[0], retirement=1_000_000 - theirs, brokerage=1_000_000, order=list(_ORDER_CONVENTIONAL), years=years)
    return dataclasses.replace(
        p, retirement=dataclasses.replace(p.retirement, partner_current_age=ages[1]),
        investments=dataclasses.replace(p.investments, current_partner_retirement_balance=theirs, **inv))


def test_partners_part_follows_their_own_age():
    withdrawn = lambda theirs, ages: ProjectionEngine(_couple(theirs, ages)).run_deterministic()[0].annual_retirement_withdrawal
    assert withdrawn(0, (65, 74)) == 0
    assert withdrawn(400_000, (65, 74)) == pytest.approx(400_000 / 25.5)
    assert withdrawn(400_000, (75, 60)) == pytest.approx(600_000 / 24.6)
    assert withdrawn(400_000, (75, 74)) == pytest.approx(600_000 / 24.6 + 400_000 / 25.5)


def test_partners_part_is_tracked_from_year_to_year():
    eng = ProjectionEngine(_couple(400_000, years=3, annual_market_return=0.05, current_pension_balance=0.0))
    theirs = 400_000
    for year, (state, snap) in enumerate(eng.iter_years()):
        assert state.partner_rmd == pytest.approx(theirs / (25.5, 24.6, 23.7)[year]) and state.rmd == state.partner_rmd
        grown = (1_000_000 if year == 0 else before) - state.rmd
        kept = snap.retirement_balance / (grown * (1 + eng._investment_return(year + 1, None)))     # after any spending draw
        theirs, before = (theirs - state.partner_rmd) * (1 + eng._investment_return(year + 1, None)) * kept, snap.retirement_balance


def test_partner_contributions_and_a_pension_change_the_split():
    eng = ProjectionEngine(_couple(400_000, ages=(66, 60)))
    state = eng._initial_state()
    eng._asset_growth(state, 1, 0.0, 0, 10_000, 30_000, 0, 0, 0, 0)
    assert state.partner_share == pytest.approx(430_000 / 1_040_000)
    eng = ProjectionEngine(_couple(400_000, ages=(66, 60), current_pension_balance=250_000))
    state, _ = next(eng.iter_years())
    assert state.retirement_balance == pytest.approx(1_250_000) and state.partner_share == pytest.approx(0.32)


def test_both_balances_count_toward_the_total():
    eng = ProjectionEngine(_couple(700_000))
    assert eng._initial_state().retirement_balance == 1_000_000
    assert eng._default_retirement_order() == ProjectionEngine(_couple(0))._default_retirement_order()


def test_rmd_and_taxable_social_security_count_in_magi():
    eng = ProjectionEngine(_plan(75))
    state = eng._initial_state()
    eng._retirement_distributions(state, 1)
    assert eng._magi_for_irmaa(state, 0.0) == pytest.approx(1_000_000 / 24.6 + 0.85 * SS)
