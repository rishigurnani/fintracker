"""RMDs from 75 (IRS Uniform Lifetime Table), with the RMD + taxable Social Security taxed in real brackets and in MAGI."""
import dataclasses

import pytest

from fintracker.models import FilingStatus
from fintracker.projections import ProjectionEngine
from fintracker.tax_engine import _federal_income_tax
from tests.test_retirement_withdrawals import _ret_plan, _ORDER_CONVENTIONAL

SS = 30_000


def _plan(age):
    p = _ret_plan(current_age=age, retirement=1_000_000, brokerage=1_000_000, order=list(_ORDER_CONVENTIONAL), years=1)
    return dataclasses.replace(p, retirement=dataclasses.replace(
        p.retirement, estimated_social_security_annual=SS, social_security_claim_age=67))


@pytest.mark.parametrize("age, rmd", [(74, 0.0), (75, 1_000_000 / 24.6)])
def test_rmd_starts_at_75_and_is_stacked_on_social_security_in_brackets(age, rmd):
    s = ProjectionEngine(_plan(age)).run_deterministic()[0]
    assert s.annual_retirement_withdrawal == pytest.approx(rmd)
    assert s.retirement_balance == pytest.approx(1_000_000 - rmd)
    assert s.annual_federal_tax == pytest.approx(
        _federal_income_tax(rmd + 0.85 * SS, FilingStatus.SINGLE, 0.0, 0.0, s.cumulative_inflation))


def test_rmd_and_taxable_social_security_count_in_magi():
    eng = ProjectionEngine(_plan(75))
    state = eng._initial_state()
    eng._retirement_distributions(state, 1)
    assert eng._magi_for_irmaa(state, 0.0) == pytest.approx(1_000_000 / 24.6 + 0.85 * SS)
