"""Shared test data builders.

The test suite constructs many FinancialPlans that share the same
zero-growth / renting / no-active-strategy skeleton and differ only in a
few fields. These composable factories keep that skeleton in one place so
individual tests express only what actually matters to them.

Every factory takes keyword overrides and merges them over sensible test
defaults, so callers pass just the fields they care about, e.g.::

    make_plan(income=IncomeProfile(...), projection_years=5)
    investments(current_liquid_cash=200_000, annual_salary_growth_rate=0.05)
"""
from fintracker.constants import TAX_YEAR
from fintracker.models import (
    FilingStatus, State,
    IncomeProfile, LifestyleProfile, Property, Residence,
    InvestmentProfile, StrategyToggles, FinancialPlan,
)


def investments(**kw) -> InvestmentProfile:
    """InvestmentProfile with market/inflation/salary-growth pinned to 0 by default.

    The taxable-dividend drag is also pinned off by default so tests that isolate a
    single accounting mechanic aren't perturbed by a balance-proportional tax; tests
    exercising the drag opt in with ``taxable_dividend_yield=...``.
    """
    return InvestmentProfile(**{
        "annual_market_return": 0.0,
        "annual_inflation_rate": 0.0,
        "annual_healthcare_inflation_rate": 0.0,
        "annual_salary_growth_rate": 0.0,
        "taxable_dividend_yield": 0.0,
        **kw,
    })


def zero_lifestyle(**kw) -> LifestyleProfile:
    """LifestyleProfile with discretionary/medical costs zeroed and medical auto-scale off."""
    return LifestyleProfile(**{
        "annual_vacation": 0,
        "monthly_other_recurring": 0,
        "annual_medical_oop": 0,
        "medical_auto_scale": False,
        **kw,
    })


def home(price, down_payment, interest_rate, name="Home", **terms) -> Property:
    """A property; pass ``bought`` for one you already own."""
    return Property(name, price, down_payment, interest_rate, **terms)


def owning(*args, more=(), **terms) -> dict:
    """Plan fields for living in a home bought and paid for this year, plus any ``more`` homes to buy later."""
    return {"properties": [home(*args, bought=TAX_YEAR, **terms), *more], "residence": Residence("Home")}


def make_plan(**overrides) -> FinancialPlan:
    """Zero-growth baseline plan: renting, no active strategies, 10-year horizon.

    Override any FinancialPlan component (income, properties, residence, lifestyle,
    investments, strategies, timeline_events, projection_years, ...).
    """
    return FinancialPlan(**{
        "income": IncomeProfile(120_000, FilingStatus.SINGLE, State.TEXAS),
        "lifestyle": LifestyleProfile(),
        "investments": investments(current_liquid_cash=500_000),
        "strategies": StrategyToggles(maximize_hsa=False, maximize_401k=False),
        "projection_years": 10,
        **overrides,
    })
