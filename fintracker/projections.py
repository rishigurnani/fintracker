"""
Long-term projection engine.

Architecture
------------
ProjectionEngine drives two public entry-points:

  run_deterministic()            → list[YearlySnapshot]
  run_monte_carlo()              → MonteCarloResult
  compute_retirement_readiness() → Optional[RetirementReadiness]

Internally, each year is processed as:

  1. _apply_timeline_events() — mutates EngineState for that year's events
  2. _compute_year()          — pure calculation; returns YearlySnapshot
       ├── _contributions()   — 401k / HSA / 529 amounts
       ├── _housing()         — cost, equity, amortisation
       ├── _lifestyle()       — medical / childcare / pets / parent care
       ├── _college()         — 529 drawdown, AOTC credit
       ├── _cars()            — loan payments, purchase/sale cash flows
       └── _asset_growth()    — new balances for all accounts
  3. _advance_state()         — rolls EngineState forward to next year
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Iterator, Optional

import numpy as np

from fintracker.constants import (
    HSA_LIMIT_SINGLE, HSA_LIMIT_FAMILY, LIMIT_SOLO_401K, ROTH_IRA_LIMIT,
    ROTH_PHASEOUT_SINGLE, ROTH_PHASEOUT_MFJ, SS_WAGE_BASE,
    HOME_SALE_EXCLUSION_SINGLE, HOME_SALE_EXCLUSION_MFJ, MORTGAGE_INTEREST_DEBT_LIMIT,
    EXCESS_BUSINESS_LOSS_LIMIT_SINGLE, EXCESS_BUSINESS_LOSS_LIMIT_MFJ,
    RMD_START_AGE, RMD_DIVISORS, TAX_YEAR, dollars_401k, irmaa_annual_surcharge, limit_401k, tax_index,
)
from fintracker.finance_math import linear_phaseout, monthly_amortized_payment
from fintracker.models import (
    BusinessProfile, CarProfile, ChildcarePhase, ChildcareProfile, EmployerMatch, KidCarProfile, MatchTier, CollegeProfile, FilingStatus, FinancialPlan,
    HousingProfile, IncomeProfile, InvestmentProfile, LifestyleProfile,
    RetirementProfile, StrategyToggles, TimelineEvent, by_filing_status,
)
from fintracker.tax_engine import TaxEngine, TaxResult, DeductionInputs, ordinary_bracket_top
from fintracker.mortgage import MortgageCalculator
# The Monte Carlo sampling/aggregation harness and the failsafe subsystem live in
# their own modules; the engine keeps thin delegators to them. MonteCarloResult is
# re-exported here so existing importers of fintracker.projections keep working.
from fintracker.montecarlo import MonteCarloResult, MonteCarloSimulator
from fintracker.failsafes import FailsafeController


# ---------------------------------------------------------------------------
# IRS / tax constants
# ---------------------------------------------------------------------------

_SE_TAX_RATE              = 0.1530   # 12.4% SS + 2.9% Medicare (uncapped combined rate)
_SE_SS_RATE               = 0.1240   # Social Security portion — stops at the wage base
_SE_MEDICARE_RATE         = 0.0290   # Medicare portion — continues on every dollar
_SE_TAX_DEDUCTIBLE_SHARE  = 0.9235
# Max share of a Social Security benefit that is taxable as ordinary income
# (IRC §86). Retirees with meaningful other income hit this 85% ceiling.
_SS_TAXABLE_FRACTION      = 0.85
_PENSION_LADDER_YEARS     = 5      # 'pension' Roth ladder: equal slices over this many years
_QBI_PHASEOUT_SINGLE      = 191_950
_QBI_PHASEOUT_MFJ         = 383_900
_AOTC_MAX_CREDIT          = 2_500
_AOTC_PHASEOUT_SINGLE_LOW  = 80_000
_AOTC_PHASEOUT_SINGLE_HIGH = 90_000
_AOTC_PHASEOUT_MFJ_LOW     = 160_000
_AOTC_PHASEOUT_MFJ_HIGH    = 180_000

_WEDDING_AGE = 26          # age a child's wedding is paid; saving runs through age 25

# Age at which traditional 401k/IRA withdrawals and Roth earnings become
# penalty-free (IRS 59½, floored to an integer since the model tracks whole-year
# ages). This is distinct from ``retirement_age`` (when earned income stops and
# the portfolio de-risks): you can retire before or after becoming penalty-free.
PENALTY_FREE_AGE = 59

# ---------------------------------------------------------------------------
# Retirement withdrawal waterfall
# ---------------------------------------------------------------------------
# Canonical set of accounts a cash-flow deficit can be funded from, in the
# fallback order used to append any source a configured order omits. Only
# ``retirement_401k`` is taxable (ordinary income); the rest are tax-free at the
# point of withdrawal in this model (brokerage cap-gains are handled elsewhere).
WITHDRAWAL_SOURCES: tuple[str, ...] = (
    "cash_buffer", "uninvested_cash", "retirement_401k", "brokerage", "roth_basis",
)

# Pre-retirement deficits keep the legacy waterfall and never touch the 401k
# (early-withdrawal penalties): cash → Roth basis → brokerage.
_PRE_RETIREMENT_ORDER: tuple[str, ...] = (
    "cash_buffer", "uninvested_cash", "roth_basis", "brokerage",
)

# Default retirement orders (cash first, Roth basis last); one is chosen from the
# starting balance mix when StrategyToggles.retirement_withdrawal_order is None.
_ORDER_BRACKET_FILL: tuple[str, ...] = (
    "cash_buffer", "uninvested_cash", "retirement_401k", "brokerage", "roth_basis",
)
_ORDER_CONVENTIONAL: tuple[str, ...] = (
    "cash_buffer", "uninvested_cash", "brokerage", "retirement_401k", "roth_basis",
)

# Lump-sum PURCHASES (down payments, one-off expenses, business, weddings) spend
# brokerage first — savings earmarked for the purchase — then cash, then (retired
# only) the 401k, then Roth basis. Uses the same waterfall engine as deficits.
_PURCHASE_ORDER: tuple[str, ...] = (
    "brokerage", "cash_buffer", "uninvested_cash", "retirement_401k", "roth_basis",
)


def _complete_order(order, fallback: tuple[str, ...]) -> list[str]:
    """Sanitise a withdrawal order: keep known keys, then append any omitted
    source in ``fallback`` order so a deficit can never be left unfunded while a
    source still has money. Unknown keys are dropped."""
    seen: list[str] = []
    for key in order or ():
        if key in WITHDRAWAL_SOURCES and key not in seen:
            seen.append(key)
    for key in fallback:
        if key not in seen:
            seen.append(key)
    return seen


def _deposit_growth_factor(annual_rate: float, period_months: float) -> float:
    """Growth multiplier for a year's deposits under sub-annual compounding.

    Annual rates are converted geometrically, so a *lump* starting balance grows by
    exactly ``(1 + annual_rate)`` regardless of the compounding period — that is the
    whole point of ``rate_period = (1 + annual)^(period/12) − 1``. The period only
    affects money paid in *during* the year: with finer compounding those deposits
    are dollar-cost-averaged across the sub-periods and earn part of a year's return
    instead of being dropped in as a year-end lump.

    Returns that factor: ``1.0`` at ``period_months == 12`` (annual — a deposit earns
    nothing extra), ``> 1`` for finer periods (e.g. monthly), ``< 1`` for coarser
    ones. Deposits are modelled as an ordinary annuity (equal instalments at the end
    of each sub-period). Derivation: FV of ``n`` end-of-period deposits summing to 1
    is ``[(1+rp)^n − 1] / (n·rp)``, and ``(1+rp)^n = 1 + annual_rate`` exactly, so the
    factor is ``annual_rate / (n·rp)``.
    """
    if period_months <= 0 or period_months == 12 or annual_rate <= -1.0:
        return 1.0
    n = 12.0 / period_months                       # compounding periods per year
    period_rate = (1.0 + annual_rate) ** (1.0 / n) - 1.0
    if abs(period_rate) < 1e-12:                    # zero return → deposits don't grow
        return 1.0
    return annual_rate / (n * period_rate)


def _available_sources(cash_buffer: float, uninvested_cash: float, ret_grown: float,
                       brok_grown: float, roth_basis: float, retired: bool) -> dict:
    """Post-growth balances a deficit can be funded from, keyed by source.

    The 401k/IRA is only offered once ``retired`` (age ≥ retirement_age); a
    negative grown brokerage cannot lend, so it is floored at 0 (a genuine
    shortfall is booked as negative brokerage by the caller).
    """
    return {
        "cash_buffer":     cash_buffer,
        "uninvested_cash": uninvested_cash,
        "retirement_401k": ret_grown if retired else 0.0,
        "brokerage":       max(0.0, brok_grown),
        "roth_basis":      roth_basis,
    }


def _fund_deficit(available: dict, order, net_deficit: float, wd_tax_rate: float):
    """Draw ``net_deficit`` net dollars from ``available`` balances in ``order``.

    ``available`` maps each :data:`WITHDRAWAL_SOURCES` key to its balance;
    ``retirement_401k`` is a *pre-tax* balance whose withdrawals are ordinary
    income, so covering $1 of deficit consumes $1/(1-t) of it (the tax is grossed
    up). Every other source is dollar-for-dollar.

    Returns ``(reductions, taxable_withdrawal, withdrawal_tax, shortfall)`` where
    ``reductions[key]`` is the balance drop for that account, ``taxable_withdrawal``
    is the pre-tax 401k draw (its MAGI contribution), ``withdrawal_tax`` the tax on
    it, and ``shortfall`` the deficit left unfunded after every source is exhausted.
    Pure — it mutates nothing.
    """
    reductions = {key: 0.0 for key in available}
    remaining  = max(0.0, net_deficit)
    taxable_withdrawal = withdrawal_tax = 0.0

    for key in order:
        if remaining <= 1e-9:
            break
        bal = available.get(key, 0.0)
        if bal <= 0:
            continue
        if key == "retirement_401k" and wd_tax_rate < 1.0:
            net_capacity = bal * (1.0 - wd_tax_rate)          # net cash this balance can deliver
            net_drawn    = min(remaining, net_capacity)
            pre_tax      = net_drawn / (1.0 - wd_tax_rate)    # gross-up for the tax
            reductions[key]     += pre_tax
            taxable_withdrawal  += pre_tax
            withdrawal_tax      += pre_tax - net_drawn
            remaining           -= net_drawn
        else:
            drawn = min(remaining, bal)
            reductions[key] += drawn
            remaining       -= drawn

    return reductions, taxable_withdrawal, withdrawal_tax, remaining


from typing import NamedTuple

class _Growth(NamedTuple):
    """Return value of _asset_growth — named fields beat an 8-tuple."""
    retirement:      float
    hsa:             float
    col529:          float
    brokerage:       float
    uninvested:      float
    cash_buffer:     float
    roth_balance:    float
    roth_basis:      float
    brokerage_gains: float   # cumulative unrealized gains within `brokerage`
    taxable_withdrawal: float = 0.0  # pre-tax 401k/IRA drawn to fund a deficit (MAGI)
    withdrawal_tax:     float = 0.0  # ordinary-income tax on that withdrawal
    brokerage_withdrawal: float = 0.0  # brokerage drawn to fund a deficit this year
    roth_withdrawal:      float = 0.0  # Roth (basis + qualified earnings) drawn this year

# ---------------------------------------------------------------------------
# Engine state — typed, explicit, no loose dicts
# ---------------------------------------------------------------------------

@dataclass
class EngineState:
    """
    Mutable state that rolls forward one year at a time.

    All income values are nominal dollars for the current projection year.
    `gross_income` is always derived as income_primary + income_partner and
    is kept in sync by every mutation that touches either component.
    """
    # The plan's settings, as changed so far by timeline events (EVENT_AMOUNTS)
    investments: InvestmentProfile
    lifestyle: LifestyleProfile

    # Income
    income_primary: float
    income_partner: float
    filing_status: FilingStatus
    is_married: bool
    is_working: bool
    is_partner_working: bool

    # Family
    num_children: int
    num_pets: int
    child_birth_years: list[int]

    # Housing
    is_renting: bool
    monthly_rent: float
    mortgage_calc: Optional[MortgageCalculator]
    amort_lookup: dict[int, float]
    mortgage_year_offset: int
    mortgage_interest_rate: float
    home_price_ref: float
    home_price_today: float         # purchase price in Year-1 prices: base for property tax and upkeep
    home_value: float
    mortgage_balance: float

    # Balances
    retirement_balance: float
    brokerage_balance: float
    brokerage_gains: float          # cumulative unrealized gains within brokerage_balance
    hsa_balance: float
    college_529_balance: float
    uninvested_cash: float
    cash_buffer: float
    business_equity: float
    business_revenue: float

    # Flags
    parent_care_active: bool

    # Roth IRA — tracked separately because withdrawal rules differ from 401k.
    # roth_contribution_basis = cumulative post-tax contributions (total basis).
    # roth_vested_basis = portion of basis that is penalty-free to withdraw:
    #   under the 5-year rule for conversions, only contributions made ≥5
    #   projection years ago are penalty-free (conservative model).
    # roth_contrib_queue = ring buffer of last 5 years' contributions;
    #   the oldest entry vests each year.
    # roth_ira_balance = total Roth value including earnings (grows at market rate).
    roth_ira_balance: float
    roth_contribution_basis: float
    roth_vested_basis: float          # penalty-free portion (≥5 yrs old)
    roth_contrib_queue: list          # list[float] of last 5 contributions, FIFO

    # Cumulative inflation factor — rolling product of (1+inf_t) for t=1..year-1.
    # Tracked in state so each year's factor is correct regardless of whether inflation
    # is constant (deterministic) or sampled per-year (Monte Carlo).
    cumulative_inflation: float
    # Parallel factor for healthcare, which compounds at its own (higher) rate.
    cumulative_healthcare_inflation: float

    # Car loan state — one dict per car
    cars: list[dict]
    # Kid car loans — one entry per child who has received a car
    kid_car_loans: list[dict]
    # Wedding sinking fund — invested value accrued per child (parallel to
    # child_birth_years); held inside brokerage, spent at the wedding.
    wedding_fund: list[float]
    # Capital gains realized so far this projection year (reset annually); taxed
    # in _compute_year. Populated by sell_brokerage().
    realized_gains_ytd: float

    # Pre-tax 401k/IRA withdrawn to fund lump-sum PURCHASES this year (reset
    # annually), e.g. a car/home down payment when brokerage+cash are exhausted.
    # Feeds MAGI/IRMAA and the reported retirement withdrawal, parallel to the
    # operating-deficit withdrawal. Populated by _fund_purchase().
    purchase_taxable_wd: float = 0.0

    # Roth drawn to fund lump-sum PURCHASES this year (reset annually), reported
    # alongside the deficit-path Roth draw. Populated by _fund_purchase().
    purchase_roth_wd: float = 0.0

    # Cash balance pension; rolled into retirement_balance at retirement.
    pension_balance: float = 0.0
    pension_rolled: float = 0.0   # pension rolled into the 401k at retirement (for the Roth ladder)
    # This year's required minimum distribution, and the ordinary income it, any Roth
    # conversion and taxable Social Security stack into brackets/MAGI (_retirement_distributions).
    rmd: float = 0.0
    roth_conversion: float = 0.0
    retirement_ordinary: float = 0.0
    # Bracket-based tax rate on the next 401k/IRA dollars (None until first computed).
    wd_tax_rate: Optional[float] = None

    # Failsafes (conditional events). `fired_failsafes` latches names that have
    # already triggered on this path (one-shot). `active_failsafes` holds the
    # in-flight actions layered onto this year's income. Both are per-path.
    fired_failsafes: set = field(default_factory=set)
    active_failsafes: list = field(default_factory=list)
    # Set by a failsafe action for the current year; consumed by _contributions.
    # Reset at the top of _evaluate_failsafes so it never persists across years.
    suspend_retirement_contributions: bool = False
    # Nominal vacation budget forced by a failsafe this year (None = use profile).
    vacation_override: Optional[float] = None
    # Multiplier applied to healthcare costs (OOP, health premium, self-LTC,
    # Medicare) this year; 1.0 = unchanged. A failsafe may cut it (e.g. 0.5).
    medical_cost_multiplier: float = 1.0

    # The primary's *realized* death year for this run (deterministic: the planning
    # death from life_expectancy_age; Monte Carlo: a per-sim draw from the death-age
    # range). Governs when actual end-of-life costs occur and the death benefit pays.
    # None = no modeled death (runs the full horizon). Distinct from the planning
    # death year used by forward-looking forecasts.
    realized_death_year: Optional[int] = None

    @property
    def gross_income(self) -> float:
        return self.income_primary + self.income_partner

    def sell_brokerage(self, amount: float) -> None:
        """Withdraw ``amount`` from brokerage, realizing a pro-rata share of its
        unrealized gains (accumulated into realized_gains_ytd for cap-gains tax).

        Single chokepoint for brokerage debits so balance, basis, and gains stay
        consistent — deposits stay plain ``+=`` (new basis, no gain realized).
        """
        if amount > 0 and self.brokerage_balance > 0:
            realized = self.brokerage_gains * min(1.0, amount / self.brokerage_balance)
            self.brokerage_gains -= realized
            self.realized_gains_ytd += realized
        self.brokerage_balance -= amount


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------

@dataclass
class YearlySnapshot:
    """Complete financial picture for a single projection year."""
    year: int

    # Income
    gross_income: float
    net_income: float
    annual_tax_total: float

    # Expenses
    annual_housing_cost: float
    annual_lifestyle_cost: float
    annual_medical_oop: float
    annual_college_cost: float
    annual_529_drawdown: float
    annual_parent_care_cost: float
    annual_retirement_contributions: float
    annual_hsa_contributions: float
    annual_hsa_withdrawal: float           # HSA spent on qualified medical this year
    annual_brokerage_contribution: float
    annual_aotc_credit: float
    annual_car_payment: float
    annual_capital_gains_tax: float
    annual_wedding_save: float

    # Cash flow
    annual_breathing_room: float

    # Assets
    retirement_balance: float
    brokerage_balance: float
    brokerage_gains: float          # unrealized gains within brokerage_balance (for cap-gains tax)
    college_529_balance: float
    home_value: float
    home_equity: float
    hsa_balance: float
    uninvested_cash: float

    # Liabilities
    mortgage_balance: float

    # Net worth
    net_worth: float

    # Meta
    filing_status: FilingStatus
    num_children: int
    is_renting: bool
    is_married: bool
    is_working: bool
    is_partner_working: bool

    # Business income and equity
    roth_ira_balance: float
    roth_contribution_basis: float
    roth_vested_basis: float
    annual_roth_contribution: float
    annual_business_income: float = 0.0
    business_equity: float = 0.0
    # Car one-off costs (for display / debugging)
    car_purchase_cost: float = 0.0
    car_sale_proceeds: float = 0.0
    annual_wedding_spend: float = 0.0   # wedding paid from the sinking fund this year
    # Intentional cash buffer (earns 0%; maintained before sweeping to brokerage)
    cash_buffer: float = 0.0
    # Cumulative price level vs projection start (the engine's own inflation factor).
    # Divide any nominal figure in this year by it to express it in today's dollars.
    cumulative_inflation: float = 1.0

    # Per-year tax breakdown. Federal is net of education credits (AOTC) so the
    # three components always sum to annual_tax_total.
    annual_federal_tax: float = 0.0
    annual_fica_tax: float = 0.0
    annual_state_tax: float = 0.0

    partner_gross_income: float = 0.0   # partner's share of gross_income

    # Newly-modelled recurring costs (all already included in the aggregate they
    # belong to — insurance premiums, self-LTC and Medicare are folded into
    # annual_lifestyle_cost; car operating cost is a separate car outflow). These
    # break them out for display and testing, mirroring how annual_medical_oop
    # itemises a slice of the lifestyle bucket.
    annual_insurance_premiums: float = 0.0   # health + disability + life
    annual_self_ltc_cost: float = 0.0        # your own long-term care
    annual_medicare_cost: float = 0.0        # base premium + IRMAA surcharge (65+)
    annual_car_operating_cost: float = 0.0   # insurance/fuel/maintenance/registration

    # Retirement drawdown: pre-tax 401k/IRA withdrawn to cover a deficit (ordinary
    # income, the IRMAA MAGI driver) and the ordinary-income tax paid on it.
    annual_retirement_withdrawal: float = 0.0
    annual_retirement_withdrawal_tax: float = 0.0

    # Brokerage drawn down to cover a deficit this year (already-taxed dollars).
    annual_brokerage_withdrawal: float = 0.0

    # Roth drawn this year (basis pre-retirement; basis + earnings once retired,
    # a qualified tax-free distribution). Deficit- and purchase-path draws combined.
    annual_roth_withdrawal: float = 0.0

    # Life-insurance death benefit paid into the estate in the year of death (0 otherwise).
    annual_life_insurance_payout: float = 0.0

    # Cash balance pension (pre-tax; rolled into retirement_balance at retirement).
    pension_balance: float = 0.0

    def to_todays_dollars(self, nominal: float) -> float:
        """Convert a nominal figure from this projection year into today's dollars."""
        return nominal / self.cumulative_inflation if self.cumulative_inflation else nominal

    @property
    def total_assets(self) -> float:
        return (
            self.retirement_balance + self.brokerage_balance
            + self.college_529_balance + self.home_equity
            + self.hsa_balance + self.uninvested_cash + self.cash_buffer
            + self.business_equity + self.pension_balance
        )

    @property
    def investable_assets(self) -> float:
        """Investable financial assets (pre-tax) — retirement, HSA, Roth, brokerage,
        and cash. Excludes home equity, the 529 (earmarked for college), and the
        business (illiquid). Single source of truth for the retirement-readiness
        pool and the app's "Total Investable Assets" line, so they cannot diverge.
        """
        return (
            self.retirement_balance + self.hsa_balance + self.roth_ira_balance
            + self.brokerage_balance + self.uninvested_cash + self.cash_buffer
            + self.pension_balance
        )

    @property
    def liquid_assets(self) -> float:
        return self.brokerage_balance


@dataclass
class RetirementReadiness:
    """Result of the retirement readiness analysis."""
    years_to_retirement: int
    retirement_year: int
    projected_balance_at_retirement: float        # tax-adjusted after-tax value
    projected_balance_pretax: float               # raw sum before tax haircut
    required_balance: float
    on_track: bool
    funded_pct: float
    annual_surplus_or_gap: float
    annual_cost_at_retirement: float   # first retirement-year cost of living (nominal)
    social_security_offset: float                    # household (primary + partner)
    partner_social_security_offset: float = 0.0      # partner's share of the above


# MonteCarloResult is defined in fintracker.montecarlo (imported at top of this
# module and re-exported for backward compatibility).


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

def _legacy_car_down(car) -> float:
    """Sum of down payments for legacy-mode cars (no next_purchase_years)."""
    if not car:
        return 0.0
    if car.next_purchase_years:
        # All cars have explicit purchase years — no upfront deduction
        return 0.0
    return car.down_payment * car.num_cars


def _after_tax_value(balance: float, taxable_base: float, rate: float) -> float:
    """Account value after a withdrawal tax that applies only to `taxable_base`.

    Making the taxable base explicit keeps each account honest: a 401k's whole
    balance is ordinary income (base == balance), whereas a taxable brokerage is
    taxed only on its gains (base == gains, not the full balance).
    """
    return balance - taxable_base * rate


def _social_security_income(annual_benefit: float, age, claim_age: int,
                            inflation_factor: float, tax_rate: float) -> float:
    """Nominal, after-tax Social Security for ONE person of ``age``.

    Returns 0 before ``claim_age``; otherwise grows the today's-dollars
    ``annual_benefit`` to nominal by ``inflation_factor`` and haircuts it by tax
    on the taxable share (up to 85%; ``tax_rate`` 0 → untaxed). Person-agnostic so
    the same primitive serves both the primary and the partner — the household
    roll-up (and the shared use by the sim and the readiness gauge) lives in
    :meth:`ProjectionEngine._social_security_for_year`.
    """
    if annual_benefit <= 0 or age is None or age < claim_age:
        return 0.0
    return annual_benefit * inflation_factor * (1.0 - _SS_TAXABLE_FRACTION * tax_rate)


def _pay_loan_year(loan: dict, annual_rate: float, term_years: int) -> float:
    """Advance one amortising loan by a single year.

    Mutates ``loan['loan_balance']`` and ``loan['loan_year']`` in place and
    returns the annual payment made this year (0 if the loan is paid off or past
    its term).  Shared by household cars and kids' cars — previously two verbatim
    copies of this block lived in ``_cars``.

    ``loan`` must carry ``loan_balance``, ``loan_year`` and ``monthly_payment``.
    """
    if loan["loan_balance"] <= 0 or loan["loan_year"] > term_years:
        return 0.0
    monthly = loan["monthly_payment"]
    # Never pay more than what remains plus this year's accrued interest.
    annual_pmt = min(monthly * 12, loan["loan_balance"] * (1 + annual_rate / 12) * 12)
    r = annual_rate / 12
    if r > 0:
        n_remaining = (term_years - (loan["loan_year"] - 1)) * 12
        loan["loan_balance"] = max(0.0, monthly * (1 - (1 + r) ** -n_remaining) / r)
    else:
        loan["loan_balance"] = max(0.0, loan["loan_balance"] - monthly * 12)
    loan["loan_year"] += 1
    return annual_pmt


class ProjectionEngine:
    """
    Runs deterministic and Monte Carlo projections for a FinancialPlan.

    Usage::

        engine = ProjectionEngine(plan)
        snapshots = engine.run_deterministic()
        mc = engine.run_monte_carlo(n_simulations=1_000)
        rr = engine.compute_retirement_readiness(snapshots)
    """

    def __init__(self, plan: FinancialPlan) -> None:
        self._plan = plan
        self._tax = TaxEngine()
        self.first_year = plan.reference_year or TAX_YEAR    # Year 1's calendar year
        self.tax_index = tax_index(self.first_year, plan.investments.annual_inflation_rate)
        # The failsafe subsystem (trigger evaluation + action application) is a
        # focused collaborator holding a back-reference to this engine. Built once
        # per engine so its path-independent medical-forecast memo is shared across
        # every simulation path.
        self._failsafes = FailsafeController(self)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def run_deterministic(self) -> list[YearlySnapshot]:
        return [snap for _, snap in self.iter_years()]

    def iter_years(self) -> Iterator[tuple[EngineState, YearlySnapshot]]:
        """Each year's snapshot with the live state behind it, before it moves to the next year."""
        state = self._initial_state()
        for year in range(1, self._horizon() + 1):
            self._apply_timeline_events(state, year)
            self._evaluate_failsafes(state, year)
            snap = self._compute_year(state, year)
            yield state, snap
            self._advance_state(state, snap)

    def run_monte_carlo(self, *args, **kwargs) -> MonteCarloResult:
        """Run N Monte Carlo simulations with randomized economic parameters.

        Thin delegator to :class:`fintracker.montecarlo.MonteCarloSimulator`,
        which owns the sampling, parallelism, and aggregation; see its ``run``
        method for the full parameter list (``n_simulations``, ``seed``,
        ``use_historical_returns``/``use_historical_inflation``, ``block_bootstrap``,
        ``mean_block_years``, and the normal-mode ``*_std`` knobs). Args are
        forwarded verbatim so callers keep using
        ``ProjectionEngine(plan).run_monte_carlo(...)`` positionally or by keyword.
        """
        return MonteCarloSimulator(self._plan).run(*args, **kwargs)

    def _run_sim_rows(self, all_mkt, all_inf, all_sg, years, amort_cache, all_death=None):
        """Run the per-sim projection loop over a batch of pre-drawn RNG rows.

        Returns ``(nw, liq, fired_list)`` — net-worth and liquid (brokerage + cash
        buffer) trajectories as ``(n_rows, n_years)`` float arrays, and the failsafe
        names that fired on each path. Returning arrays (not nested lists) keeps the
        cross-process transfer and the percentile aggregation cheap. This is the sole
        per-sim loop; ``run_monte_carlo`` calls it directly (serial) or ships
        row-slices to worker processes, with identical aggregation either way.

        ``all_death`` (optional, one realized death year per row) makes each path end
        at its own death: the years strictly after it are filled with NaN so the
        aggregator can drop the dead (survivors-only). When None, every path runs the
        full ``years`` span against the deterministic death — the pre-range behaviour.
        """
        all_nw: list[list[float]] = []
        all_liq: list[list[float]] = []
        fired_list: list[list[str]] = []
        n_years = len(years)
        for sim_idx in range(len(all_mkt)):
            mkt = all_mkt[sim_idx]
            inf = all_inf[sim_idx]
            sg  = all_sg[sim_idx]
            state = self._initial_state(amort_cache)
            if all_death is not None:
                state.realized_death_year = int(all_death[sim_idx])
            death = state.realized_death_year
            sim_nw:  list[float] = []
            sim_liq: list[float] = []
            for i, year in enumerate(years):
                if death is not None and year > death:
                    # Dead: pad the remaining years with NaN (survivors-only
                    # aggregation drops them) and stop — no post-death cashflows.
                    sim_nw.extend([float("nan")] * (n_years - i))
                    sim_liq.extend([float("nan")] * (n_years - i))
                    break
                self._apply_timeline_events(state, year, amort_cache)
                self._evaluate_failsafes(state, year)
                snap = self._compute_year(
                    state, year,
                    market_return_override=float(mkt[i]),
                    inflation_override=float(inf[i]),
                    salary_growth_override=float(sg[i]),
                )
                sim_nw.append(snap.net_worth)
                # Liquid position = brokerage + cash_buffer: both are accessible.
                # Measuring brokerage alone understates liquidity when a buffer exists.
                sim_liq.append(snap.brokerage_balance + snap.cash_buffer)
                self._advance_state(state, snap,
                                    market_return=float(mkt[i]),
                                    inflation=float(inf[i]),
                                    salary_growth=float(sg[i]))
            all_nw.append(sim_nw)
            all_liq.append(sim_liq)
            fired_list.append(list(state.fired_failsafes))
        return np.array(all_nw), np.array(all_liq), fired_list

    def compute_retirement_readiness(
        self,
        snapshots: Optional[list[YearlySnapshot]] = None,
        withdrawal_tax_rate: Optional[float] = None,
        capital_gains_rate: Optional[float] = None,
    ) -> Optional[RetirementReadiness]:
        """
        withdrawal_tax_rate and capital_gains_rate override the values in
        RetirementProfile when provided — avoids rebuilding a new ProjectionEngine
        just to display after-tax retirement readiness in the UI.
        """
        """
        Returns None when no RetirementProfile is configured.

        Required balance = the present value of the ACTUAL projected cost of life
        after retirement. For every retirement year we take the real modelled
        outflow (housing + lifestyle + car) net of Social Security, then discount
        it back to the retirement year at ``expected_post_retirement_return``:

            required = Σ_t  max(0, cost_t - ss_t) / (1 + r)^(t - retirement_year)

        This tracks the true, non-flat cost curve — mortgage payoff, the spending
        smile, healthcare inflation, and end-of-life care all flow through — rather
        than assuming a flat ``desired_annual_income``.
        """
        rp = self._plan.retirement
        if rp is None:
            return None

        if snapshots is None:
            snapshots = self.run_deterministic()

        inflation    = self._plan.investments.annual_inflation_rate
        years_to_ret = rp.years_to_retirement

        # Projected balance = all investable assets at retirement year
        # (same pool used by the Retirement Readiness panel — single source of truth)
        snap = next((s for s in snapshots if s.year == years_to_ret), snapshots[-1])
        # Apply post-retirement withdrawal taxes to get the after-tax spendable value.
        # Roth and HSA are tax-free; 401k/IRA are taxed at ordinary income rates;
        # brokerage is taxed at capital gains rates on withdrawal.
        # Both tax rates default to 0% for backward compatibility.
        r401k_tax = (withdrawal_tax_rate if withdrawal_tax_rate is not None
                     else rp.retirement_withdrawal_tax_rate)
        # Retirement haircut uses the (typically lower) retirement drawdown rate.
        cap_gains  = (capital_gains_rate if capital_gains_rate is not None
                      else self._retirement_cap_gains_rate())
        projected_pretax = snap.investable_assets
        projected = (
            # 401k/IRA: entire balance is ordinary income on withdrawal.
            _after_tax_value(snap.retirement_balance + snap.pension_balance,
                             snap.retirement_balance + snap.pension_balance, r401k_tax)
            + snap.hsa_balance                           # HSA: tax-free (medical)
            + snap.roth_ira_balance                      # Roth: fully tax-free
            # Brokerage: capital gains apply to the gains only, not the cost basis.
            + _after_tax_value(snap.brokerage_balance, snap.brokerage_gains, cap_gains)
            + snap.uninvested_cash + snap.cash_buffer    # Cash: already post-tax
        )

        # Required nest egg = PV of the ACTUAL projected cost of life after
        # retirement (housing + lifestyle + car each year), net of Social Security,
        # discounted back to the retirement year at the post-retirement return.
        r, g, n = rp.expected_post_retirement_return, inflation, rp.years_in_retirement
        retirement_snaps = [s for s in snapshots if s.year > years_to_ret]
        required = 0.0
        for s in retirement_snaps:
            # Same SS definition the year-by-year sim uses (household, claim-age
            # gated, inflation-grown, taxed on up to 85%) — one source of truth so
            # the gauge and the projection/Monte Carlo can never disagree.
            ss_t     = self._social_security_for_year(
                s.year, (1 + inflation) ** (s.year - 1), r401k_tax)
            cost_t   = (s.annual_housing_cost + s.annual_lifestyle_cost
                        + s.annual_car_operating_cost)
            net_need = max(0.0, cost_t - ss_t)
            required += net_need / (1 + r) ** (s.year - years_to_ret)

        # First retirement-year cost + SS at retirement, surfaced in the caption.
        first_ret = retirement_snaps[0] if retirement_snaps else snap
        annual_cost_at_retirement = (first_ret.annual_housing_cost
                                     + first_ret.annual_lifestyle_cost
                                     + first_ret.annual_car_operating_cost)
        ss_primary, ss_partner = self._ss_split_for_year(
            years_to_ret + 1, (1 + inflation) ** years_to_ret, r401k_tax)
        ss_nominal = ss_primary + ss_partner

        funded_pct  = projected / required if required > 0 else math.inf
        balance_gap = projected - required

        # Convert balance surplus/gap to annual income equivalent
        # Using the same growing annuity formula in reverse
        if r == 0:
            annual_gap = balance_gap / n if n > 0 else 0.0
        elif abs(r - g) < 1e-9:
            annual_gap = balance_gap * (1 + r) / n if n > 0 else 0.0
        else:
            annual_gap = balance_gap * (r - g) / (1 - ((1 + g) / (1 + r)) ** n)

        return RetirementReadiness(
            years_to_retirement=years_to_ret,
            retirement_year=snap.year,
            projected_balance_at_retirement=projected,
            projected_balance_pretax=projected_pretax,
            required_balance=required,
            on_track=projected >= required,
            funded_pct=funded_pct,
            annual_surplus_or_gap=annual_gap,
            annual_cost_at_retirement=annual_cost_at_retirement,
            social_security_offset=ss_nominal,
            partner_social_security_offset=ss_partner,
        )

    # ------------------------------------------------------------------ #
    # State initialisation                                                 #
    # ------------------------------------------------------------------ #

    def _initial_state(self, amort_cache: Optional[dict] = None) -> EngineState:
        p   = self._plan
        inv = p.investments
        is_married = p.income.filing_status == FilingStatus.MARRIED_FILING_JOINTLY

        mortgage_calc = None
        amort_lookup: dict[int, float] = {}
        if not p.housing.is_renting and p.housing.loan_amount > 0:
            mortgage_calc = MortgageCalculator(p.housing, inv.annual_home_appreciation_rate)
            amort_lookup  = self._amort_lookup(mortgage_calc)

        initial_brokerage = (
            inv.current_liquid_cash
            - inv.one_time_upcoming_expenses
            - (p.housing.down_payment if not p.housing.is_renting else 0.0)
            # Only deduct down payments for legacy cars (pre-purchased at projection start).
            # Cars with next_purchase_years pay theirs when bought, via _cars().
            - (_legacy_car_down(p.car))
            + inv.current_brokerage_balance
        )

        state = EngineState(
            investments=inv,
            lifestyle=p.lifestyle,
            income_primary=p.income.gross_annual_income,
            income_partner=p.income.spouse_gross_annual_income,
            filing_status=p.income.filing_status,
            is_married=is_married,
            is_working=True,
            is_partner_working=p.income.spouse_gross_annual_income > 0,
            num_children=p.lifestyle.num_children,
            num_pets=p.lifestyle.num_pets,
            child_birth_years=[0] * p.lifestyle.num_children,
            is_renting=p.housing.is_renting,
            monthly_rent=p.housing.monthly_rent,
            mortgage_calc=mortgage_calc,
            amort_lookup=amort_lookup,
            mortgage_year_offset=0,
            mortgage_interest_rate=p.housing.interest_rate,
            home_price_ref=p.housing.home_price,
            home_price_today=p.housing.home_price,
            home_value=p.housing.home_price if not p.housing.is_renting else 0.0,
            mortgage_balance=p.housing.loan_amount if not p.housing.is_renting else 0.0,
            retirement_balance=inv.current_retirement_balance,
            brokerage_balance=initial_brokerage,
            # Starting brokerage is treated as all cost basis (no embedded gains);
            # gains accrue from projected market appreciation going forward.
            brokerage_gains=0.0,
            hsa_balance=inv.current_hsa_balance,
            college_529_balance=inv.current_529_balance,
            uninvested_cash=0.0,
            cash_buffer=0.0,
            parent_care_active=p.lifestyle.annual_parent_care_cost > 0,
            roth_ira_balance=p.investments.current_roth_ira_balance,
            roth_contribution_basis=p.investments.current_roth_ira_balance,
            # Existing balance is assumed to be fully vested (owner has had it ≥5 yrs)
            roth_vested_basis=p.investments.current_roth_ira_balance,
            roth_contrib_queue=[],
            pension_balance=inv.current_pension_balance,
            cumulative_inflation=1.0,
            cumulative_healthcare_inflation=1.0,
            cars=self._init_cars(p.car),
            kid_car_loans=[],
            wedding_fund=[0.0] * p.lifestyle.num_children,
            realized_gains_ytd=0.0,
            business_equity=0.0,
            business_revenue=(p.business.annual_revenue if p.business else 0.0),
            # Default to the planning death; Monte Carlo overrides per simulation.
            realized_death_year=self._death_year(),
        )
        # What past events left behind: the home, children, changed amounts.
        for ev in sorted(p.timeline_events, key=lambda e: e.year):
            if ev.year < 1:
                self._apply_event(state, ev, amort_cache)
        return state

    @staticmethod
    def _amort_lookup(mc: MortgageCalculator) -> dict[int, float]:
        return {row.year: row.balance for row in mc.full_schedule() if row.month % 12 == 0}

    def _init_cars(self, car: Optional[CarProfile]) -> list[dict]:
        """One state-dict per car: its current loan and the year it is next bought.

        A car with a planned year (next_purchase_years) is owned loan-free until then;
        if that year is already past, the loan from its latest purchase continues.
        Cars without one are financed at projection start, staggered a year apart.
        """
        cars = []
        for i in range(car.num_cars if car else 0):
            cycle = car.replace_every_years
            planned = car.next_purchase_years[i] if i < len(car.next_purchase_years or []) else None
            c = {"loan_balance": 0.0, "loan_year": 1, "monthly_payment": 0.0, "next_buy_year": planned}
            if planned is None or planned < 1:
                last = 1 - i if planned is None else planned + -planned // cycle * cycle
                years_paid = 0 if planned is None else 1 - last
                deflator = (1 + self._plan.investments.annual_inflation_rate) ** years_paid
                principal = max(0.0, car.car_price - car.down_payment) / deflator
                c.update(loan_balance=principal, next_buy_year=last + cycle,
                         monthly_payment=self._car_monthly_pi(principal, car.loan_rate, car.loan_term_years))
                for _ in range(years_paid):
                    _pay_loan_year(c, car.loan_rate, car.loan_term_years)
            cars.append(c)
        return cars

    # ------------------------------------------------------------------ #
    # Timeline events                                                      #
    # ------------------------------------------------------------------ #

    def _apply_timeline_events(self, state: EngineState, year: int, _amort_cache: Optional[dict] = None) -> None:
        p = self._plan
        state.realized_gains_ytd = 0.0   # reset the year's realized-gains tally
        state.purchase_taxable_wd = 0.0  # reset the year's purchase-driven 401k draw
        state.purchase_roth_wd = 0.0     # reset the year's purchase-driven Roth draw
        for ev in p.events_for_year(year):
            self._apply_event(state, ev, _amort_cache)
        self._apply_auto_retirement(state, year)
        self._retirement_distributions(state, year)   # after retiring: income is final

    def _apply_event(self, state: EngineState, ev: TimelineEvent, _amort_cache: Optional[dict] = None) -> None:
        """Apply one event. Past ones (year < 1) are replayed at the start for what they left behind."""
        if ev.marriage:
            state.filing_status = FilingStatus.MARRIED_FILING_JOINTLY
            state.is_married    = True

        if ev.new_child:
            birth = ev.child_birth_year_override if ev.child_birth_year_override is not None else ev.year
            state.child_birth_years.append(birth)
            # A child already born has a fund that has been growing since birth.
            state.wedding_fund.append(sum(
                state.lifestyle.annual_wedding_fund_per_child * (1 + state.investments.annual_market_return) ** k
                for k in range(1 - ev.year)))
            state.num_children += 1

        if ev.new_pet:
            state.num_pets += 1

        # Work continuity
        if ev.stop_working:
            state.is_working    = False
            state.income_primary = 0.0
        if ev.resume_working:
            state.is_working    = True
        if ev.partner_stop_working:
            state.is_partner_working = False
            state.income_partner     = 0.0
        if ev.partner_resume_working:
            state.is_partner_working = True

        # Income changes (must come after stop/resume so resume + income_change works)
        if ev.income_change is not None:
            state.income_primary = ev.income_change
        if ev.partner_income_change is not None:
            state.income_partner = ev.partner_income_change

        # Parent care
        if ev.start_parent_care:
            state.parent_care_active = True
        if ev.stop_parent_care:
            state.parent_care_active = False

        # Contributions and spending
        for section in ("investments", "lifestyle"):
            profile = getattr(state, section)
            setattr(state, section, replace(
                profile, **{k: v for k, v in ev.amounts.items() if hasattr(profile, k)}))

        # One-off cash
        state.brokerage_balance += ev.extra_one_time_income
        self._fund_purchase(state, ev.extra_one_time_expense, ev.year)

        # Home purchase
        if ev.buy_home:
            self._apply_home_purchase(state, ev, _amort_cache)

    def _apply_auto_retirement(self, state: EngineState, year: int) -> None:
        """Stop earned income when the primary reaches retirement_age.

        Previously the projection kept paying a growing salary past
        retirement_age unless a manual stop_working event was added, decoupling
        the projection from the retirement-readiness view. This fires once, in
        the year the primary first reaches retirement_age (the crossing year, or
        year 1 if already at/past it), mirroring a stop_working event for both
        the primary and the partner, who is assumed to retire when the primary does. A later resume_working event still overrides it. No-op unless a
        RetirementProfile is configured with auto_retire=True.
        """
        rp = self._plan.retirement
        if not rp or not rp.auto_retire:
            return
        age = self._age_in_year(year)
        if age is None or age < rp.retirement_age:
            return
        # Only at the crossing (first year age >= retirement_age); afterwards the
        # is_working=False state persists on its own and must not re-zero income
        # a resume_working event may have restored.
        if not (year == 1 or (age - 1) < rp.retirement_age):
            return
        # Cash balance pension: lump-sum rollover into the 401k/IRA, from which it
        # is drawn down and taxed like any other pre-tax balance.
        state.retirement_balance += state.pension_balance
        state.pension_rolled, state.pension_balance = state.pension_balance, 0.0
        if state.is_working:
            state.is_working = False
            state.income_primary = 0.0
        if state.is_partner_working:
            state.is_partner_working = False
            state.income_partner = 0.0

    # ------------------------------------------------------------------ #
    # Failsafes — conditional events checked against live state each year  #
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # Failsafes — evaluation + application live in FailsafeController; these  #
    # thin delegators keep the engine's internal call sites (and existing     #
    # tests that reach for them) working unchanged.                           #
    # ------------------------------------------------------------------ #

    def _evaluate_failsafes(self, state: EngineState, year: int) -> None:
        """Arm newly-triggered failsafes and apply active ones (see FailsafeController)."""
        self._failsafes.evaluate(state, year)

    def _failsafe_metric(self, state: EngineState, metric: str, year: int) -> float:
        """Value of a failsafe trigger metric from live start-of-year state."""
        return self._failsafes.metric(state, metric, year)

    def _pv_future_medical(self, state: EngineState, year: int) -> float:
        """PV of anticipated future medical bills (memoised; see FailsafeController)."""
        return self._failsafes.pv_future_medical(state, year)

    def _apply_home_purchase(self, state: EngineState, ev, _amort_cache: Optional[dict] = None) -> None:
        p          = self._plan
        new_price  = ev.new_home_price or ev.home_price_override or state.home_value
        new_down   = ev.new_home_down_payment or new_price * 0.20
        new_rate   = ev.new_home_interest_rate or state.mortgage_interest_rate

        past = ev.year < 1     # already paid for: only what it left behind applies
        if ev.sell_current_home and not state.is_renting and not past:
            equity   = max(0.0, state.home_value - state.mortgage_balance)
            proceeds = equity - state.home_value * ev.seller_closing_cost_rate
            state.brokerage_balance += max(0.0, proceeds)
            # Capital gain on the sale = amount realised (net of selling costs) minus
            # the cost basis (home_price_ref = purchase price). The IRC §121 primary-
            # residence exclusion shelters the first $250k/$500k; the rest is a
            # long-term gain. Route it through realized_gains_ytd so the existing
            # cap-gains-tax line taxes it and it also lifts MAGI (→ IRMAA), exactly
            # like any other realised gain — rather than landing in brokerage untaxed.
            amount_realized = state.home_value * (1 - ev.seller_closing_cost_rate)
            gain            = max(0.0, amount_realized - state.home_price_ref)
            exclusion       = (HOME_SALE_EXCLUSION_MFJ if state.is_married
                               else HOME_SALE_EXCLUSION_SINGLE)
            state.realized_gains_ytd += max(0.0, gain - exclusion)

        if not past:
            self._fund_purchase(state, new_down + new_price * ev.buyer_closing_cost_rate, ev.year)

        new_hp = HousingProfile(
            home_price=new_price, down_payment=new_down, interest_rate=new_rate,
            loan_term_years=p.housing.loan_term_years,
            annual_property_tax_rate=p.housing.annual_property_tax_rate,
            annual_insurance=p.housing.annual_insurance,
            annual_maintenance_rate=p.housing.annual_maintenance_rate,
            pmi_annual_rate=p.housing.pmi_annual_rate,
        )
        new_calc = MortgageCalculator(new_hp, p.investments.annual_home_appreciation_rate)
        _ck = (new_price, new_down, new_rate, p.housing.loan_term_years)

        state.mortgage_calc        = new_calc
        state.amort_lookup         = (_amort_cache[_ck] if _amort_cache and _ck in _amort_cache
                                      else self._amort_lookup(new_calc))
        state.mortgage_year_offset = ev.year - 1
        state.mortgage_interest_rate = new_rate
        state.home_price_ref       = new_price
        years_owned = max(0, 1 - ev.year)
        bought_at = state.cumulative_inflation / (1 + p.investments.annual_inflation_rate) ** years_owned
        state.home_price_today     = new_price / bought_at
        state.home_value           = new_price * (1 + p.investments.annual_home_appreciation_rate) ** years_owned
        state.mortgage_balance     = (state.amort_lookup.get(years_owned, 0.0) if past
                                      else new_hp.loan_amount)
        state.is_renting           = False

    # ------------------------------------------------------------------ #
    # Year computation — orchestrator + focused helpers                   #
    # ------------------------------------------------------------------ #

    def _compute_year(
        self,
        state: EngineState,
        year: int,
        market_return_override: Optional[float] = None,
        inflation_override: Optional[float] = None,
        salary_growth_override: Optional[float] = None,
    ) -> YearlySnapshot:
        p   = self._plan
        inv = state.investments
        mkt = self._investment_return(year, market_return_override)
        inf = inflation_override if inflation_override is not None else inv.annual_inflation_rate
        # cumulative_inflation is the rolling product of (1+rate) for all prior years.
        # Using it directly — rather than (1+this_year_rate)^(year-1) — is correct
        # whether inflation is constant OR varies year-to-year (Monte Carlo).
        inf_f = state.cumulative_inflation
        hc_f  = state.cumulative_healthcare_inflation

        # --- Contributions & tax ---
        hsa, k401, partner_k401, r529, employer_match = self._contributions(state, year)
        biz_net, biz_se_tax, biz_equity, biz_solo_401k, biz_taxable = self._business(state, year, inf_f)
        # Itemizable deductions (mortgage interest + SALT) — the engine takes the
        # larger of these and the standard deduction. Shared by the income-tax and
        # capital-gains calls so both see the same deduction.
        deductions = self._itemized_deductions(state, year, inf_f)
        # Taxable SS + RMD: ordinary income stacked on wages in the brackets, no FICA (as business profit).
        extra_ordinary = biz_taxable + state.retirement_ordinary
        tax, aotc, tax_breakdown = self._tax_and_credits(
            state, year, hsa, k401, r529, inf_f, deductions,
            business_taxable_income=extra_ordinary)

        # Roth IRA contribution (post-tax — no deduction, reduces net income).
        # Limit: per person × (2 if married), indexed. A *direct*
        # contribution is available whenever an amount is configured — independent of
        # the backdoor toggle — but it phases out over the MAGI income limit (the
        # inflation-indexed Roth phase-out band). use_backdoor_roth is the high-earner
        # route: it bypasses the income limit and contributes the full amount. (The
        # earlier code contributed $0 unless the backdoor toggle was on, silently
        # dropping an ordinary under-the-limit Roth contribution.)
        tax_f        = self._tax_f(state)
        roth_limit   = ROTH_IRA_LIMIT * tax_f * (2 if state.is_married else 1)
        # The IRS also caps it at the household's earned income (pay plus business profit).
        roth_desired = min(inv.annual_roth_ira_contribution, roth_limit, state.gross_income + max(0.0, biz_net))
        if roth_desired <= 0:
            roth_contrib = 0.0
        elif self._plan.strategies.use_backdoor_roth:
            roth_contrib = roth_desired
        else:
            lo, hi = by_filing_status(state.filing_status, ROTH_PHASEOUT_SINGLE, ROTH_PHASEOUT_MFJ)
            magi = self._magi_for_irmaa(state, biz_net)
            roth_contrib = roth_desired * linear_phaseout(magi, lo * tax_f, hi * tax_f)

        # SE tax and the solo-401k are already netted inside biz_net, and the income
        # tax on business profit is folded into `tax` (see _tax_and_credits), so they
        # must NOT be subtracted again here — the old line double-counted both.
        net_income = state.gross_income + biz_net + state.rmd - tax - hsa - k401 - partner_k401 - roth_contrib

        # --- Expenses ---
        housing_cost, home_equity, home_value, eoy_mortgage = self._housing(state, year, inf_f)
        lifestyle_base, medical_oop, parent_care, insurance_premiums, self_ltc = self._lifestyle(state, inf_f, hc_f, year)
        college_gross, drawdown_529, net_college, annual_529_save = self._college(state, year, inf_f, r529)
        wedding_save, wedding_spend = self._weddings(state, year, mkt)
        car_pmt, car_purchase, car_sale, car_operating = self._cars(state, year, inf_f)
        brokerage_earmark = inv.annual_brokerage_contribution
        # Wedding savings stay invested in brokerage until the wedding, so route
        # them into the brokerage inflow instead of letting them leave the books.
        brokerage_inflow = brokerage_earmark + wedding_save

        # Capital-gains tax on gains realized this year (home sale, plus brokerage
        # sold to fund purchases — accrued in realized_gains_ytd). Taxed through the
        # real 0/15/20% LTCG brackets stacked on this year's ordinary taxable income,
        # so a gain in a low-income year is taxed lightly and a large lumpy gain
        # reaches 20% automatically — no hand-set flat rate. (The flat
        # capital_gains_tax_rate now only feeds the retirement-readiness haircut.)
        tmp_inc, tmp_inv = self._tax_profiles(state, hsa, k401, r529)

        # Brokerage tax drag: a taxable account throws off dividends every year that
        # are taxed as paid — unlike a 401k. Model a dividend yield on the start-of-
        # year balance, taxed at the same preferential 0/15/20 federal rate as LTCG
        # (+ state ordinary). The dividend itself is reinvested (it is part of the
        # total market return), so only the tax leaks out — the real drag on taxable
        # compounding the old model missed (brokerage grew tax-free like a 401k).
        annual_dividend = max(0.0, state.brokerage_balance) * inv.taxable_dividend_yield

        # Realized LTCG and qualified dividends share ONE preferential-rate stack:
        # they occupy a single 0%/15%/20% schedule sitting on top of this year's
        # ordinary taxable income, so they must be taxed TOGETHER in one combined
        # call. Taxing the gain and the dividend in two separate calls (the old
        # behaviour) let each re-use the 0%/15% bands from the same ordinary-income
        # floor, under-taxing whenever their sum straddles a bracket breakpoint
        # (e.g. a low-income year with a sizeable gain plus the dividend yield).
        # Business profit is ordinary income, so it lifts the floor the preferential
        # stack sits on (a gain stacks on W-2 *and* business taxable income). Passing
        # gross_income_override here is safe — capital_gains_tax computes no FICA, so
        # business income is not double-charged payroll tax (unlike the income-tax call).
        preferential_income = max(0.0, state.realized_gains_ytd) + annual_dividend
        preferential_tax = self._tax.capital_gains_tax(
            preferential_income, tmp_inc, tmp_inv, p.strategies,
            num_children=state.num_children, inflation_factor=tax_f, deductions=deductions,
            gross_income_override=state.gross_income + extra_ordinary, tax_year=self.first_year + year - 1)

        # Net Investment Income Tax (3.8%): realized gains + dividends are net
        # investment income, taxed where MAGI clears the statutory threshold. Uses
        # the same MAGI the IRMAA calc builds (earned + business + realized gains),
        # plus this year's dividends.
        nii  = max(0.0, state.realized_gains_ytd) + annual_dividend
        magi = self._magi_for_irmaa(state, biz_net) + annual_dividend
        niit = self._tax.net_investment_income_tax(magi, nii, state.filing_status)

        # Total investment tax that leaks from cash flow this year: the combined
        # LTCG + qualified-dividend preferential-rate tax + NIIT. (Reported together
        # on the cap-gains line — all are investment taxes.)
        cap_gains_tax = preferential_tax + niit

        # HSA pays qualified medical expenses tax-free, which the model previously
        # ignored (the HSA only ever grew, ballooning absurdly). We spend it in
        # RETIREMENT, not as incurred: with maximize_hsa the account is a retirement
        # health vehicle — you let it compound tax-free while working (paying medical
        # from income) and draw it down for the large medical/LTC costs of later
        # life. Out-of-pocket + long-term care are known here and claim the HSA
        # first; Medicare (which depends on MAGI) claims the remainder inside the
        # fixed point below. Drawn from the grown, post-contribution HSA and capped
        # at its balance, so it never goes negative.
        retired          = self._is_retired(year)
        hsa_available    = state.hsa_balance * (1 + mkt) + hsa
        hsa_medical_paid = (min(medical_oop + self_ltc, max(0.0, hsa_available))
                            if retired else 0.0)
        hsa_remaining    = max(0.0, hsa_available - hsa_medical_paid) if retired else 0.0

        # Social Security (primary + partner) is spendable retirement income
        # (nominal, gross: its tax is in `tax` above), so it reduces what the
        # portfolio must cover — flowing through the year-by-year sim (and thus the
        # Monte Carlo), grown by the realized inflation path (its COLA).
        ss_income = self._social_security_for_year(year, inf_f, 0.0)

        # Breathing room excluding Medicare (which depends on MAGI, resolved below).
        # The HSA-funded slice of medical is added back: it is paid from the HSA,
        # so it does not draw on income or the cash waterfall.
        base_breathing_room = (
            net_income
            + ss_income
            - housing_cost
            - lifestyle_base
            + hsa_medical_paid
            - annual_529_save
            - net_college
            - brokerage_inflow
            - car_pmt
            - car_operating
            - cap_gains_tax
        )
        if self._is_penalty_free(year):  # bracket rate over the band a 401k draw for this deficit fills
            step = max(-base_breathing_room, 1_000 * inf_f)
            state.wd_tax_rate = (self._tax_and_credits(state, year, hsa, k401, r529, inf_f, deductions,
                                 business_taxable_income=extra_ordinary + step)[0] - tax) / step

        # Medicare + IRMAA (65+) is a healthcare cost folded into the lifestyle
        # bucket. IRMAA depends on MAGI, which depends on the 401k/IRA withdrawal
        # used to fund the retirement deficit, which in turn depends on Medicare
        # (a spending item) — and the HSA can pay Medicare tax-free, shrinking that
        # withdrawal and hence MAGI. Resolve the whole loop with a short fixed-point
        # iteration: each pass previews the withdrawal for the current deficit (net
        # of the HSA's Medicare payment), recomputes MAGI → Medicare, and stops once
        # Medicare stabilises (Medicare is tiny next to the IRMAA bracket widths).
        medicare_cost, hsa_for_medicare = self._solve_medicare(
            state, year, hc_f, mkt, biz_net, base_breathing_room,
            k401 + biz_solo_401k + employer_match, partner_k401, brokerage_inflow,
            hsa_remaining,
        )
        # Medicare is a healthcare cost too, so a medical-cost failsafe cuts it.
        # Keep the HSA-funded slice consistent — it can't exceed the reduced bill.
        medicare_cost *= state.medical_cost_multiplier
        hsa_for_medicare = min(hsa_for_medicare, medicare_cost)
        lifestyle_cost  = lifestyle_base + medicare_cost
        # The HSA-funded slice of Medicare is added back (paid from the HSA, not cash).
        breathing_room  = base_breathing_room - medicare_cost + hsa_for_medicare
        total_hsa_drawn = hsa_medical_paid + hsa_for_medicare

        # --- Asset growth ---
        g = self._asset_growth(
            state, year, mkt, hsa, k401 + biz_solo_401k + employer_match, partner_k401,
            annual_529_save, drawdown_529, brokerage_inflow, breathing_room,
            roth_contrib=roth_contrib,
            roth_basis_available=state.roth_vested_basis,
            annual_expenses=lifestyle_cost + housing_cost,
            hsa_medical_paid=total_hsa_drawn,
        )

        # Life-insurance death benefit: a fixed nominal payout into the estate in
        # the year the primary dies (the final projected year). Not inflated (level
        # term coverage) and not spendable income — it lands straight in net worth.
        life_payout = p.lifestyle.annual_life_insurance_death_benefit if self._is_death_year(state, year) else 0.0

        pension = self._pension(state)
        nw = (pension + g.retirement + g.hsa + g.col529 + g.roth_balance + g.brokerage + home_equity
              + g.uninvested + g.cash_buffer + biz_equity + life_payout)

        return YearlySnapshot(
            year=year,
            gross_income=state.gross_income,
            partner_gross_income=state.income_partner,
            net_income=net_income,
            annual_tax_total=tax,
            annual_housing_cost=housing_cost,
            annual_lifestyle_cost=lifestyle_cost,
            annual_medical_oop=medical_oop,
            annual_college_cost=college_gross,
            annual_529_drawdown=drawdown_529,
            annual_parent_care_cost=parent_care,
            annual_retirement_contributions=k401 + partner_k401 + employer_match,
            annual_hsa_contributions=hsa,
            annual_hsa_withdrawal=total_hsa_drawn,
            annual_brokerage_contribution=brokerage_earmark,
            annual_aotc_credit=aotc,
            annual_federal_tax=max(0.0, tax_breakdown.federal_income_tax - aotc),
            annual_fica_tax=tax_breakdown.total_fica,
            annual_state_tax=tax_breakdown.state_income_tax,
            annual_car_payment=car_pmt,
            annual_capital_gains_tax=cap_gains_tax,
            annual_wedding_save=wedding_save,
            annual_wedding_spend=wedding_spend,
            annual_breathing_room=breathing_room,
            retirement_balance=g.retirement,
            brokerage_balance=g.brokerage,
            brokerage_gains=g.brokerage_gains,
            college_529_balance=g.col529,
            home_value=home_value,
            home_equity=home_equity,
            hsa_balance=g.hsa,
            uninvested_cash=g.uninvested,
            cash_buffer=g.cash_buffer,
            mortgage_balance=eoy_mortgage,
            net_worth=nw,
            filing_status=state.filing_status,
            num_children=state.num_children,
            is_renting=state.is_renting,
            is_married=state.is_married,
            is_working=state.is_working,
            is_partner_working=state.is_partner_working,
            roth_ira_balance=g.roth_balance,
            roth_contribution_basis=g.roth_basis,
            roth_vested_basis=state.roth_vested_basis,
            annual_roth_contribution=roth_contrib,
            annual_business_income=biz_net,
            business_equity=biz_equity,
            car_purchase_cost=car_purchase,
            car_sale_proceeds=car_sale,
            cumulative_inflation=inf_f,
            annual_insurance_premiums=insurance_premiums,
            annual_self_ltc_cost=self_ltc,
            annual_medicare_cost=medicare_cost,
            annual_car_operating_cost=car_operating,
            annual_retirement_withdrawal=g.taxable_withdrawal + state.purchase_taxable_wd + state.rmd,
            annual_retirement_withdrawal_tax=g.withdrawal_tax + state.purchase_taxable_wd * self._wd_rate(state),
            annual_brokerage_withdrawal=g.brokerage_withdrawal,
            annual_roth_withdrawal=g.roth_withdrawal + state.purchase_roth_wd,
            annual_life_insurance_payout=life_payout,
            pension_balance=pension,
        )

    # ------------------------------------------------------------------ #
    # Computation helpers                                                  #
    # ------------------------------------------------------------------ #

    def _tax_f(self, state: EngineState) -> float:
        """Factor that moves TAX_YEAR's thresholds and limits to the current year's prices."""
        return state.cumulative_inflation * self.tax_index

    def _age_in_year(self, year: int, partner: bool = False) -> Optional[int]:
        """Your (or your partner's) age in a projection year; None without a RetirementProfile.

        Single source of age for every age-aware rule. A partner with no birthday
        set is taken to be your age.
        """
        rp = self._plan.retirement
        if not rp:
            return None
        return ((partner and rp.partner_current_age) or rp.current_age) + (year - 1)

    def _medicare_enrolled(self, is_married: bool, year: int) -> int:
        """How many of you are on Medicare, each by your own age."""
        ages = [self._age_in_year(year, partner) for partner in (False, True)[:1 + is_married]]
        return sum(age is not None and age >= self._plan.retirement.medicare_start_age for age in ages)

    def _ss_split_for_year(self, year: int, inflation_factor: float, tax_rate: float) -> tuple[float, float]:
        """``(primary, partner)`` nominal after-tax Social Security for ``year``.

        Each person is gated by their own age and claim age (the partner's age
        defaults to the primary's when ``partner_current_age`` is unset), then
        grown/taxed by the shared :func:`_social_security_income`. The dollar
        benefits are auto-estimated at config load (see ``config._auto_estimate_ss``).
        """
        rp = self._plan.retirement
        if rp is None:
            return 0.0, 0.0
        primary = _social_security_income(
            rp.estimated_social_security_annual, self._age_in_year(year),
            rp.social_security_claim_age or rp.retirement_age, inflation_factor, tax_rate)
        partner = _social_security_income(
            rp.partner_social_security_annual, self._age_in_year(year, partner=True),
            rp.partner_social_security_claim_age or rp.retirement_age, inflation_factor, tax_rate)
        return primary, partner

    def _social_security_for_year(self, year: int, inflation_factor: float, tax_rate: float) -> float:
        """Household (primary + partner) SS — shared by the sim and the readiness gauge."""
        primary, partner = self._ss_split_for_year(year, inflation_factor, tax_rate)
        return primary + partner

    def _retirement_distributions(self, state: EngineState, year: int) -> None:
        """RMD (prior year-end 401k/IRA / IRS Uniform Lifetime divisor; spendable) and Roth-ladder
        conversion (taxed, not spendable); with taxable SS they set retirement_ordinary."""
        age = self._age_in_year(year)
        idx = None if age is None or age < RMD_START_AGE else min(age - RMD_START_AGE, len(RMD_DIVISORS) - 1)
        state.rmd = max(0.0, state.retirement_balance) / RMD_DIVISORS[idx] if idx is not None else 0.0
        taxable_ss = _SS_TAXABLE_FRACTION * self._social_security_for_year(year, state.cumulative_inflation, 0.0)
        conv = min(self._roth_conversion(state, age, state.rmd + taxable_ss), max(0.0, state.retirement_balance - state.rmd))
        state.retirement_balance -= state.rmd + conv
        state.roth_ira_balance += conv
        state.roth_contribution_basis += conv
        state.roth_vested_basis += conv   # converted past 59½: penalty-free
        state.roth_conversion = conv
        state.retirement_ordinary = state.rmd + taxable_ss + conv

    def _roth_conversion(self, state: EngineState, age: Optional[int], other_ordinary: float) -> float:
        """Conversion wanted from retirement until RMDs: 'pension' = rolled pension in equal slices;
        'fill_bracket' = room to the top of roth_ladder_top_rate above wages, RMD and taxable SS."""
        s, rp = self._plan.strategies, self._plan.retirement
        in_window = rp is not None and age is not None and rp.retirement_age <= age < RMD_START_AGE
        if not (s.use_roth_ladder and in_window):
            return 0.0
        if s.roth_ladder_mode == "pension":
            return state.pension_rolled / _PENSION_LADDER_YEARS if age < rp.retirement_age + _PENSION_LADDER_YEARS else 0.0
        top = ordinary_bracket_top(s.roth_ladder_top_rate, state.filing_status, self._tax_f(state))
        return max(0.0, top - state.gross_income - other_ordinary)

    def _wd_rate(self, state: EngineState) -> float:
        """Tax rate on pre-tax 401k/IRA draws: the bracket rate _compute_year sets,
        else (before the first penalty-free year) the flat retirement_withdrawal_tax_rate."""
        rp = self._plan.retirement
        return state.wd_tax_rate if state.wd_tax_rate is not None else (rp.retirement_withdrawal_tax_rate if rp else 0.0)

    def _death_year(self) -> Optional[int]:
        """The *planning* death year — projection year the primary reaches
        life_expectancy_age — or None when unset.

        This is the horizon forward-looking decisions plan against (the deterministic
        endpoint, and every forecast such as the medical-burden failsafe): you plan
        to your life expectancy, not to the realized death you can't foresee. The
        *realized* death (which may differ in Monte Carlo) lives on EngineState —
        see ``_realized_death_year`` / ``_is_death_year``.
        """
        rp = self._plan.retirement
        if rp is None or rp.life_expectancy_age is None:
            return None
        return max(1, rp.life_expectancy_age - rp.current_age + 1)

    def _mc_death_bounds(self) -> Optional[tuple[int, int]]:
        """Realized-death-year range [min, max] for Monte Carlo, or None.

        Active only when BOTH death_age_min and death_age_max are set on the
        RetirementProfile; converts ages to projection years (floored at 1) and
        orders them defensively. None → MC uses the deterministic planning death.
        """
        rp = self._plan.retirement
        if rp is None or rp.death_age_min is None or rp.death_age_max is None:
            return None
        lo = max(1, rp.death_age_min - rp.current_age + 1)
        hi = max(1, rp.death_age_max - rp.current_age + 1)
        return (min(lo, hi), max(lo, hi))

    def _horizon(self) -> int:
        """Number of years the *deterministic* projection runs — through the planning
        death year (extending past or truncating projection_years) when set, else
        projection_years. Monte Carlo computes its own horizon from the death range;
        see MonteCarloSimulator."""
        death = self._death_year()
        return death if death is not None else self._plan.projection_years

    def _is_death_year(self, state: EngineState, year: int) -> bool:
        """Whether ``year`` is the primary's *realized* death year for this run."""
        return year == state.realized_death_year

    def _self_ltc_active(self, year: int, death_year: Optional[int]) -> bool:
        """Whether self-funded long-term care applies in ``year``, relative to the
        supplied ``death_year``.

        Modeled as the final ``self_ltc_years_before_death`` years of life, through
        the death year inclusive (N=1 is the death year alone; N=3 the death year
        plus the two before it). ``death_year`` is the *realized* death for actual
        costs (``_lifestyle``) but the *planning* death for forecasts (the failsafe
        medical projection), so the caller passes whichever is right — the gate
        logic stays in one place. None death year or a non-positive window → never.
        """
        n = self._plan.lifestyle.self_ltc_years_before_death
        if n <= 0 or death_year is None:
            return False
        return 0 <= death_year - year < n

    def _pension(self, state: EngineState) -> float:
        """Year-end cash balance pension: grows at its credited rate (not the market)
        plus this year's pay credit, a share of gross income (0 once income stops)."""
        inv, pr = self._plan.investments, self._plan.investments.pension_interest_rate
        return (state.pension_balance * (1 + pr) + inv.pension_pay_credit_pct * state.income_primary
                * _deposit_growth_factor(pr, inv.compounding_period_months))

    def _is_retired(self, year: int) -> bool:
        """True once the primary reaches retirement_age (needs a RetirementProfile).

        Marks when earned income stops, the portfolio de-risks, and the HSA switches
        from accumulating to paying medical. Distinct from :meth:`_is_penalty_free`,
        which gates penalty-free access to the 401k/IRA and Roth earnings.
        """
        rp = self._plan.retirement
        if rp is None:
            return False
        age = self._age_in_year(year)
        return age is not None and age >= rp.retirement_age

    def _is_penalty_free(self, year: int) -> bool:
        """True once the primary is past 59½ — when the 401k/IRA and Roth earnings
        become penalty-free to withdraw, independent of ``retirement_age``.

        Someone who retires early (before 59½) still cannot tap those accounts
        without penalty; someone past 59½ but still working can. Needs a
        RetirementProfile for the age basis.
        """
        rp = self._plan.retirement
        if rp is None:
            return False
        age = self._age_in_year(year)
        return age is not None and age >= PENALTY_FREE_AGE

    def _investment_return(self, year: int, override: Optional[float]) -> float:
        """Single source of truth for this year's investment growth rate.

        A Monte-Carlo ``override`` (a sampled return) always wins. Otherwise the
        portfolio de-risks at retirement: retired years grow at the
        RetirementProfile's ``expected_post_retirement_return`` rather than the
        accumulation-phase ``annual_market_return``. This keeps the year-by-year
        projection consistent with the retirement-readiness calc, which discounts
        the cost stream at the same post-retirement rate.
        """
        if override is not None:
            return override
        rp = self._plan.retirement
        if rp is not None and self._is_retired(year):
            return rp.expected_post_retirement_return
        return self._plan.investments.annual_market_return

    def _default_retirement_order(self) -> list[str]:
        """Pick a withdrawal order from the starting balance mix.

        A large traditional 401k/IRA relative to the brokerage favours the
        "bracket-fill" order (draw the 401k before the brokerage) to shrink future
        RMDs and smooth taxes; otherwise the conventional order spends the
        already-taxed brokerage first and lets the 401k keep deferring.
        """
        inv = self._plan.investments
        if inv.current_retirement_balance >= inv.current_brokerage_balance:
            return list(_ORDER_BRACKET_FILL)
        return list(_ORDER_CONVENTIONAL)

    def _withdrawal_order(self, penalty_free: bool) -> list[str]:
        """Complete, sanitised source order for funding a deficit this year.

        Before 59½ the 401k is off-limits (penalty), so the pre-retirement order
        runs; once penalty-free the configured/default retirement order applies and
        the 401k participates.
        """
        if not penalty_free:
            return _complete_order(_PRE_RETIREMENT_ORDER, _PRE_RETIREMENT_ORDER)
        configured = self._plan.strategies.retirement_withdrawal_order
        base = configured if configured else self._default_retirement_order()
        return _complete_order(base, WITHDRAWAL_SOURCES)

    def _cap_gains_rate(self) -> float:
        """Long-term capital-gains rate: InvestmentProfile first, with
        RetirementProfile.capital_gains_tax_rate as a backward-compatible fallback."""
        rate = self._plan.investments.capital_gains_tax_rate
        if rate:
            return rate
        rp = self._plan.retirement
        return rp.capital_gains_tax_rate if rp else 0.0

    def _retirement_cap_gains_rate(self) -> float:
        """Effective cap-gains rate for the retirement-readiness haircut on the
        *remaining unrealized* gains.

        SIMPLIFIED ASSUMPTION: a retiree draws the brokerage down gradually and
        often sits in the 0%/15% LTCG bracket, so this can be set lower than the
        working-years rate. Falls back to the accumulation rate when unset.
        """
        rate = self._plan.investments.retirement_capital_gains_tax_rate
        return rate if rate is not None else self._cap_gains_rate()

    def _contributions(
        self, state: EngineState, year: int
    ) -> tuple[float, float, float, float]:
        """Returns (hsa, k401, partner_k401, r529)."""
        inv   = state.investments
        strat = self._plan.strategies

        is_family = state.is_married or state.num_children > 0
        tax_f     = self._tax_f(state)
        hsa_limit = (HSA_LIMIT_FAMILY if is_family else HSA_LIMIT_SINGLE) * tax_f
        # Medicare enrollment ends HSA eligibility.
        on_medicare = self._medicare_enrolled(False, year) > 0
        hsa       = min(inv.annual_hsa_contribution, hsa_limit) if strat.maximize_hsa and not on_medicare else 0.0

        # Age-aware 401k ceiling: catch-up (age 50+) vs base, by each person's own
        # age this projection year.  Without a RetirementProfile the age is
        # unknown and limit_401k falls back to the catch-up ceiling.
        # Deferrals come out of a paycheck, so each person's pay is also a ceiling.
        k401         = min(dollars_401k(inv.annual_401k_contribution, state.income_primary),
                           limit_401k(self._age_in_year(year), tax_f), state.income_primary)
        partner_k401 = min(dollars_401k(inv.partner_annual_401k_contribution, state.income_partner),
                           limit_401k(self._age_in_year(year, partner=True), tax_f), state.income_partner)

        # Employer match — free money, goes straight to retirement, no tax impact on employee
        employer_match = 0.0
        if inv.employer_match is not None:
            employer_match = inv.employer_match.compute_match(
                employee_contribution=k401,
                gross_salary=state.income_primary,
                projection_year=year,
            )

        # 529: stop contributing once all children have graduated (only enforced
        # when a CollegeProfile is configured)
        col = self._plan.college
        if col and state.child_birth_years:
            graduated = all(
                (year - by) >= col.start_age + col.years_per_child
                for by in state.child_birth_years
            )
            r529 = 0.0 if graduated else inv.annual_529_contribution
        else:
            r529 = inv.annual_529_contribution

        # A failsafe may suspend 401k/IRA deferrals this year; the employer match
        # is contingent on the employee contribution, so it goes too. HSA/529 are
        # separate account types and are left untouched.
        if state.suspend_retirement_contributions:
            k401 = partner_k401 = employer_match = 0.0

        return hsa, k401, partner_k401, r529, employer_match

    def _tax_profiles(self, state: EngineState, hsa: float, k401: float, r529: float):
        """Build the per-year (IncomeProfile, InvestmentProfile) the tax engine needs.

        Shared by the ordinary income-tax call and the capital-gains call so both
        see the same income, filing status, state, and deductions.
        """
        p = self._plan
        tmp_inc = IncomeProfile(
            gross_annual_income=state.income_primary,
            spouse_gross_annual_income=state.income_partner,
            filing_status=state.filing_status,
            state=p.income.state,
            other_state_flat_rate=p.income.other_state_flat_rate,
        )
        tmp_inv = InvestmentProfile(
            annual_hsa_contribution=hsa,
            annual_401k_contribution=k401,
            annual_529_contribution=r529,
        )
        return tmp_inc, tmp_inv

    def _mortgage_interest_for_year(self, state: EngineState, year: int) -> float:
        """Deductible mortgage interest for the current projection year.

        Derived exactly from the amortization schedule already held in state: annual
        P&I payment less the principal actually paid down this year (begin balance −
        end balance). Zero when renting, owned outright, or the loan term is over.
        """
        mc = state.mortgage_calc
        if mc is None or state.is_renting:
            return 0.0
        mortgage_yr = year - state.mortgage_year_offset
        if mortgage_yr < 1 or mortgage_yr > mc._p.loan_term_years:
            return 0.0
        begin = state.mortgage_balance
        end   = state.amort_lookup.get(mortgage_yr, begin)
        principal_paid = max(0.0, begin - end)
        annual_pi = mc.monthly_pi_payment() * 12
        deductible_share = min(1.0, MORTGAGE_INTEREST_DEBT_LIMIT / max(1.0, (begin + end) / 2))
        return max(0.0, annual_pi - principal_paid) * deductible_share

    def _itemized_deductions(self, state: EngineState, year: int, inf_f: float) -> DeductionInputs:
        """Year's itemizable federal deductions: mortgage interest + property tax.

        The tax engine adds state income tax to property tax, caps the SALT sum, and
        takes max(standard, itemized). Renters have neither, so the standard
        deduction always wins for them (unchanged behaviour).
        """
        if state.is_renting:
            return DeductionInputs()
        property_tax = state.home_price_today * self._plan.housing.annual_property_tax_rate * inf_f
        return DeductionInputs(
            mortgage_interest=self._mortgage_interest_for_year(state, year),
            property_tax=property_tax,
        )

    def _tax_and_credits(
        self,
        state: EngineState,
        year: int,
        hsa: float,
        k401: float,
        r529: float,
        inf_f: float,
        deductions: Optional[DeductionInputs] = None,
        business_taxable_income: float = 0.0,
    ) -> tuple[float, float, TaxResult]:
        """Returns (effective_tax, aotc_credit, tax_breakdown).

        ``business_taxable_income`` is pass-through profit (net of its deductions;
        negative for a loss) that is ordinary income on top of W-2 wages. It is
        folded into the federal/state income tax but NOT into FICA — business income
        pays self-employment tax separately, so charging it payroll FICA here too
        would double-tax it.
        """
        p = self._plan
        tmp_inc, tmp_inv = self._tax_profiles(state, hsa, k401, r529)
        # Inflation-index the tax brackets/deductions to this projection
        # year, mirroring the IRS's annual indexing (prevents nominal bracket creep).
        breakdown = self._tax.calculate(tmp_inc, tmp_inv, p.strategies,
                                        num_children=state.num_children,
                                        inflation_factor=self._tax_f(state),
                                        deductions=deductions, tax_year=self.first_year + year - 1)
        if business_taxable_income:
            # Re-run the income tax with business profit layered onto W-2 wages and
            # adopt ITS federal + state figures (the marginal income tax on the
            # business income, bracket-climbing included). FICA stays the W-2-only
            # result above — business income is not subject to payroll FICA here. A
            # loss lowers the override below W-2, so federal/state tax falls: the loss
            # offsets W-2 income (already capped at the §461(l) limit in _business).
            with_biz = self._tax.calculate(
                tmp_inc, tmp_inv, p.strategies, num_children=state.num_children,
                inflation_factor=self._tax_f(state), deductions=deductions, tax_year=self.first_year + year - 1,
                gross_income_override=state.gross_income + business_taxable_income)
            breakdown.federal_income_tax = with_biz.federal_income_tax
            breakdown.state_income_tax = with_biz.state_income_tax
        aotc     = self._aotc_credit(state, year, state.gross_income, state.is_married, inf_f)
        eff_tax  = max(0.0, breakdown.total_annual_tax - aotc)
        return eff_tax, aotc, breakdown

    def _housing(
        self, state: EngineState, year: int, inf_f: float
    ) -> tuple[float, float, float, float]:
        """Returns (annual_cost, home_equity, home_value, eoy_mortgage_balance)."""
        p = self._plan
        if state.is_renting:
            # monthly_rent is advanced each year by annual_rent_increase_rate
            # in _advance_state — already in nominal terms, no inf_f needed.
            return state.monthly_rent * 12, 0.0, 0.0, 0.0

        mc = state.mortgage_calc
        if mc:
            ref           = state.home_price_ref
            monthly_other = (
                state.home_price_today * (p.housing.annual_property_tax_rate + p.housing.annual_maintenance_rate)
                + p.housing.annual_insurance
            ) / 12 * inf_f

            mortgage_yr   = year - state.mortgage_year_offset
            # Once the loan term is over the mortgage is paid off: stop charging
            # P&I (and PMI) and bill only the ongoing carrying costs. Without this
            # the fixed payment kept being charged for the whole projection.
            if mortgage_yr > mc._p.loan_term_years:
                monthly_pi = pmi = 0.0
            else:
                monthly_pi = mc.monthly_pi_payment()
                pmi = (
                    mc._pmi_payment(state.mortgage_balance)
                    if state.mortgage_balance / ref > 0.80 and mc._p.requires_pmi else 0.0
                )
            cost = (monthly_pi + monthly_other + pmi) * 12

            eoy_balance   = state.amort_lookup.get(mortgage_yr, state.mortgage_balance)
            equity        = max(0.0, state.home_value - eoy_balance)
            return cost, equity, state.home_value, eoy_balance

        # Owned outright
        cost = (
            state.home_price_today * (p.housing.annual_property_tax_rate + p.housing.annual_maintenance_rate)
            + p.housing.annual_insurance
        ) * inf_f
        return cost, state.home_value, state.home_value, 0.0

    def _lifestyle(
        self, state: EngineState, inf_f: float, hc_f: float, year: int = 1
    ) -> tuple[float, float, float, float, float]:
        """Returns (annual_lifestyle, medical_oop, parent_care, insurance_premiums, self_ltc).

        ``inf_f`` is the general cumulative-inflation factor; ``hc_f`` is the
        (typically higher) healthcare factor applied to medical OOP, the health-
        insurance premium, and your own long-term care.
        """
        lif = state.lifestyle
        age = self._age_in_year(year)
        med_mult = state.medical_cost_multiplier   # failsafe may cut healthcare costs

        medical     = lif.scaled_medical_oop(state.is_married, state.num_children) * hc_f * med_mult
        has_pets    = lif.pets_until_age is None or age is None or age < lif.pets_until_age
        pets        = state.num_pets * lif.annual_pet_cost * inf_f * has_pets
        vacation    = (state.vacation_override if state.vacation_override is not None
                       else lif.annual_vacation * inf_f)
        other       = lif.monthly_other_recurring * 12 * inf_f
        parent_care = lif.annual_parent_care_cost * inf_f if state.parent_care_active else 0.0

        # Insurance premiums (see LifestyleProfile). Disability replaces earned
        # income, so it lapses when you stop working; health (the employee share)
        # applies while working and pre-Medicare, after which the RetirementProfile
        # Medicare model takes over; life is charged every year until zeroed.
        # Only the health share tracks healthcare inflation; disability/life follow
        # the general rate.
        medicare_age = self._plan.retirement.medicare_start_age if self._plan.retirement else 65
        health       = (lif.annual_health_insurance_premium * hc_f * med_mult
                        if state.is_working and (age is None or age < medicare_age) else 0.0)
        disability   = (lif.annual_disability_insurance_premium if state.is_working else 0.0) * inf_f
        premiums     = health + disability + lif.annual_life_insurance_premium * inf_f

        # Your own long-term care — the final N years of life relative to the
        # *realized* death (see _self_ltc_active); a failsafe may scale it via med_mult.
        self_ltc = (lif.annual_self_ltc_cost * hc_f * med_mult
                    if self._self_ltc_active(year, state.realized_death_year) else 0.0)

        # Childcare: age-bracketed profile takes priority over flat monthly_childcare.
        # Each child's age is computed from their birth year for accurate per-child costs.
        if lif.childcare_profile and state.child_birth_years:
            childcare = sum(
                lif.childcare_profile.monthly_cost_at_age(year - by) * 12 * inf_f
                for by in state.child_birth_years
            )
        else:
            childcare = state.num_children * lif.monthly_childcare * 12 * inf_f

        # Retirement "spending smile": scale discretionary spending (vacation,
        # pets, monthly "other") down in later life. Healthcare, insurance, care,
        # LTC, and childcare are excluded — they keep tracking inflation/age.
        smile = (self._plan.retirement.discretionary_spending_factor(age)
                 if self._plan.retirement else 1.0)
        discretionary = (pets + vacation + other) * smile

        total = (medical + childcare + parent_care + premiums + self_ltc
                 + discretionary)
        return total, medical, parent_care, premiums, self_ltc

    def _magi_for_irmaa(self, state: EngineState, biz_net: float,
                        taxable_withdrawal: float = 0.0) -> float:
        """MAGI used to place the household in an IRMAA bracket, in nominal dollars.

        Built from income the engine actually recognises: earned + business
        income, realised capital gains this year, and the pre-tax 401k/IRA
        withdrawal used to fund a retirement deficit (ordinary income). In
        retirement, earned income is ~0 and the withdrawal is the dominant term,
        so IRMAA now tracks the real taxable draw rather than a proxy.
        """
        return (
            state.gross_income
            + max(0.0, biz_net)
            + max(0.0, state.realized_gains_ytd)
            + max(0.0, taxable_withdrawal)
            + max(0.0, state.purchase_taxable_wd)   # 401k tapped for a lump-sum purchase
            + state.retirement_ordinary             # taxable Social Security + RMD
        )

    def _medicare(self, state: EngineState, year: int, magi: float,
                  hc_f: float) -> float:
        """Annual Medicare cost (base premium + IRMAA surcharge) once age >= start.

        Requires a RetirementProfile (for age and the premium); returns 0 before
        Medicare age or when no RetirementProfile is configured. The base premium and
        the IRMAA surcharge are charged per person enrolled. Premium and surcharge dollars grow at
        the healthcare rate (``hc_f``); the IRMAA bracket thresholds are CPI-indexed
        at the general rate, mirroring how the SSA re-indexes them.
        """
        rp  = self._plan.retirement
        enrolled = self._medicare_enrolled(state.is_married, year)
        if not enrolled:
            return 0.0
        base      = rp.annual_medicare_premium * hc_f * enrolled
        surcharge = irmaa_annual_surcharge(magi, state.is_married, self._tax_f(state)) * hc_f * enrolled
        surcharge *= tax_index(self.first_year, self._plan.investments.annual_healthcare_inflation_rate)
        return base + surcharge

    def _solve_medicare(self, state: EngineState, year: int, hc_f: float,
                        mkt: float, biz_net: float, base_breathing_room: float,
                        k401_total: float, partner_k401: float, brokerage_inflow: float,
                        hsa_remaining: float = 0.0) -> tuple[float, float]:
        """Medicare cost, resolving the IRMAA↔withdrawal↔Medicare loop.

        Returns ``(medicare_cost, hsa_for_medicare)`` — the Medicare bill and the
        tax-free slice of it the HSA pays (0 when the HSA is exhausted by earlier
        medical or the household is not retired).

        Medicare (a spending item) enlarges any retirement deficit, which enlarges
        the taxable 401k withdrawal that funds it, which raises MAGI and hence
        IRMAA — and the HSA can pay Medicare tax-free, shrinking that withdrawal.
        This previews the withdrawal with the *same* waterfall the actual funding
        uses (so MAGI is self-consistent), nets out the HSA's Medicare payment, and
        iterates; it converges almost immediately because Medicare is small relative
        to the IRMAA bracket widths. Below Medicare age it short-circuits with no
        iteration.
        """
        if not self._medicare_enrolled(state.is_married, year):
            # Below Medicare eligibility the cost is $0 regardless of MAGI, so skip
            # the MAGI/withdrawal machinery entirely (the common pre-65 years).
            return 0.0, 0.0
        if not self._is_retired(year) and self._medicare(state, year, 0.0, hc_f) == 0.0:
            # Not old enough for Medicare and not tapping the 401k → no feedback.
            return self._medicare(state, year, self._magi_for_irmaa(state, biz_net), hc_f), 0.0

        penalty_free = self._is_penalty_free(year)
        order    = self._withdrawal_order(penalty_free)
        wd_rate  = self._wd_rate(state)
        ret_grown  = state.retirement_balance * (1 + mkt) + k401_total + partner_k401
        brok_grown = state.brokerage_balance * (1 + mkt) + brokerage_inflow
        roth_avail = state.roth_ira_balance if penalty_free else state.roth_vested_basis
        available  = _available_sources(state.cash_buffer, state.uninvested_cash, ret_grown,
                                        brok_grown, roth_avail, penalty_free)

        medicare = 0.0
        for _ in range(6):
            hsa_for_medicare = min(medicare, hsa_remaining)
            # HSA pays its slice of Medicare, so only the rest enlarges the deficit.
            deficit = max(0.0, -(base_breathing_room - medicare + hsa_for_medicare))
            _, taxable_wd, _, _ = _fund_deficit(available, order, deficit, wd_rate)
            magi = self._magi_for_irmaa(state, biz_net, taxable_wd)
            updated = self._medicare(state, year, magi, hc_f)
            if abs(updated - medicare) < 1.0:
                return updated, min(updated, hsa_remaining)
            medicare = updated
        return medicare, min(medicare, hsa_remaining)

    def _college(
        self,
        state: EngineState,
        year: int,
        inf_f: float,
        r529: float,
    ) -> tuple[float, float, float, float]:
        """Returns (gross_cost, drawdown_529, net_from_brokerage, annual_529_save)."""
        col = self._plan.college
        annual_529_save = r529 * state.num_children

        if not col or not state.child_birth_years:
            return 0.0, 0.0, 0.0, annual_529_save

        # 529 available = current balance + this year's contributions (same-year drawdown allowed)
        available = state.college_529_balance + annual_529_save
        gross, drawdown, remaining = 0.0, 0.0, available

        for by in state.child_birth_years:
            age = year - by
            if col.start_age <= age < col.start_age + col.years_per_child:
                cost    = col.annual_cost_per_child * inf_f
                gross  += cost
                drawn   = min(remaining, cost)
                drawdown += drawn
                remaining -= drawn

        net_brokerage = max(0.0, gross - drawdown)
        return gross, drawdown, net_brokerage, annual_529_save

    def _aotc_credit(
        self,
        state: EngineState,
        year: int,
        gross_income: float,
        is_married: bool,
        inf_f: float,
    ) -> float:
        col = self._plan.college
        if not col or not col.use_aotc_credit:
            return 0.0

        low  = by_filing_status(is_married, _AOTC_PHASEOUT_SINGLE_LOW, _AOTC_PHASEOUT_MFJ_LOW)
        high = by_filing_status(is_married, _AOTC_PHASEOUT_SINGLE_HIGH, _AOTC_PHASEOUT_MFJ_HIGH)
        phase = linear_phaseout(gross_income, low, high)

        eligible = sum(
            1 for by in state.child_birth_years
            if col.start_age <= (year - by) < col.start_age + min(col.years_per_child, 4)
            and (year - by - col.start_age + 1) <= min(col.years_per_child, 4)
        )
        return eligible * _AOTC_MAX_CREDIT * phase

    def _weddings(self, state: EngineState, year: int, mkt: float) -> tuple[float, float]:
        """Wedding sinking fund — save, invested in brokerage, then spend at the wedding.

        Returns (annual_savings, wedding_spend). Each child's fund accrues the
        per-child rate and grows at the market rate while it waits; at the wedding
        it is paid out of brokerage (where it was held). Contributions run through
        age 25 (age < _WEDDING_AGE), matching the legacy stop age, so the yearly
        savings figure is unchanged; the payout lands when the child turns 26.
        """
        rate = self._plan.lifestyle.annual_wedding_fund_per_child
        if not rate:
            return 0.0, 0.0
        dep_f = _deposit_growth_factor(mkt, self._plan.investments.compounding_period_months)
        save = spend = 0.0
        for i, by in enumerate(state.child_birth_years):
            age = year - by
            state.wedding_fund[i] *= (1 + mkt)        # invested alongside brokerage
            if age < _WEDDING_AGE:
                state.wedding_fund[i] += rate * dep_f  # deposit earns partial-year growth
                save += rate                           # cash saved (reported nominal)
            elif age == _WEDDING_AGE:
                spend += state.wedding_fund[i]         # wedding paid from the accrued fund
                state.wedding_fund[i] = 0.0
        self._fund_purchase(state, spend, year)        # fund was held in brokerage
        return save, spend

    def _business(
        self,
        state: EngineState,
        year: int,
        inf_f: float = 1.0,
    ) -> tuple[float, float, float, float, float]:
        """
        Returns (net_income, se_tax, business_equity, solo_401k_contribution,
                 taxable_business_income).

        net_income   — owner's take-home after SE tax and retirement contributions
                       (before income tax); flows into breathing room
        se_tax       — self-employment tax owed (shown separately in cash flow)
        business_equity — current business asset value (net_profit × multiple)
        solo_401k_contribution — amount deposited to retirement this year
        taxable_business_income — the ordinary income the profit adds to the 1040
                       (net of ½-SE / health / solo-401k / QBI); negative for a loss,
                       capped at the §461(l) limit. _compute_year income-taxes this.

        Revenue is stored in state.business_revenue and grown in _advance_state.
        The initial_investment (today's dollars) is deducted from brokerage in the start year.
        """
        biz = self._plan.business
        if biz is None or year < biz.start_year:
            return 0.0, 0.0, state.business_equity, 0.0, 0.0

        # One-time initial investment in start year
        if year == biz.start_year and biz.initial_investment > 0:
            self._fund_purchase(state, biz.initial_investment * inf_f, year)

        # Business sale: liquidate equity into brokerage once, then silence permanently.
        if biz.sale_year is not None and year >= biz.sale_year:
            if year == biz.sale_year:
                proceeds = state.business_equity  # already scaled by ownership_pct
                state.brokerage_balance += proceeds
            return 0.0, 0.0, 0.0, 0.0, 0.0

        revenue    = state.business_revenue
        net_profit = revenue * (1.0 - biz.expense_ratio) * biz.ownership_pct

        # --- Self-employment tax ---
        # SE tax = 12.4% Social Security + 2.9% Medicare on 92.35% of net profit.
        # Only POSITIVE profit is subject to SE tax — a loss owes none, so the base is
        # floored at 0 (the old code let a loss drive se_base negative, producing a
        # nonsensical negative SE "credit"). The Social Security portion stops at the
        # (inflation-indexed) wage base and coordinates with the owner's W-2 wages,
        # which have already consumed part of the base; Medicare continues on every
        # dollar. The employer half is deductible from AGI.
        se_profit   = max(0.0, net_profit)
        se_base     = se_profit * _SE_TAX_DEDUCTIBLE_SHARE
        wage_base   = SS_WAGE_BASE * self._tax_f(state)
        w2_ss_wages = min(max(0.0, state.income_primary), wage_base)
        ss_taxable  = max(0.0, min(se_base, wage_base - w2_ss_wages))
        se_tax      = ss_taxable * _SE_SS_RATE + se_base * _SE_MEDICARE_RATE
        employer_half_deduction = se_tax / 2.0

        # --- Health insurance deduction (only against positive profit) ---
        hi_deduction = min(biz.self_employed_health_insurance, se_profit)

        # --- QBI deduction ---
        # 20% of qualified business income, phased out above income thresholds.
        # Simplified: apply phase-out linearly over a $50k window above the limit.
        # A loss yields no QBI deduction (a negative-QBI carryforward isn't modelled).
        qbi_deduction = 0.0
        if biz.use_qbi_deduction and net_profit > 0:
            limit = by_filing_status(state.is_married, _QBI_PHASEOUT_SINGLE, _QBI_PHASEOUT_MFJ)
            phase = linear_phaseout(state.gross_income + net_profit, limit, limit + 50_000)
            qbi_deduction = net_profit * 0.20 * phase

        # --- Solo 401k ---
        # Capped at IRS limit and net profit (can't contribute more than earned)
        solo_k = min(biz.solo_401k_contribution, LIMIT_SOLO_401K * self._tax_f(state), se_profit)

        # --- SEP-IRA ---
        # Up to 25% of net self-employment income (after SE tax deduction)
        sep_base = max(0.0, net_profit - employer_half_deduction)
        sep = min(biz.sep_ira_contribution, 0.25 * sep_base)
        # SEP flows into retirement alongside solo 401k
        solo_k_total = min(solo_k + sep, LIMIT_SOLO_401K * self._tax_f(state))

        # --- Taxable business income (the amount that lands on the 1040) ---
        # Pass-through profit is ordinary income stacked on W-2 wages, reduced by the
        # above-the-line deductions (½ SE tax, SE health insurance, solo-401k/SEP) and
        # the below-the-line QBI deduction. _compute_year income-taxes this figure. A
        # loss flows through negative and offsets W-2 income in-year, capped at the
        # inflation-indexed §461(l) excess-business-loss limit (the excess would carry
        # forward as an NOL, which isn't modelled). The old code computed the health /
        # QBI deductions here, then discarded them and never income-taxed the profit.
        taxable_business_income = (net_profit - employer_half_deduction
                                   - hi_deduction - solo_k_total - qbi_deduction)
        excess_loss_limit = by_filing_status(
            state.is_married, EXCESS_BUSINESS_LOSS_LIMIT_SINGLE,
            EXCESS_BUSINESS_LOSS_LIMIT_MFJ) * self._tax_f(state)
        taxable_business_income = max(taxable_business_income, -excess_loss_limit)

        # --- Net income to owner (take-home before income tax) ---
        # Owner's cash after SE tax and retirement contributions. _compute_year then
        # subtracts the income tax on taxable_business_income; SE tax and the solo-401k
        # are netted here exactly once, so the caller must not subtract them again.
        net_income = net_profit - se_tax - solo_k_total

        # --- Business equity ---
        biz_equity = net_profit * biz.equity_multiple

        return net_income, se_tax, biz_equity, solo_k_total, taxable_business_income

    def _fund_purchase(self, state: EngineState, amount: float, year: int) -> None:
        """Fund a lump-sum outflow from the full asset waterfall.

        Order: brokerage (realizing gains, as before) → cash buffer → uninvested
        cash → 401k/IRA (only once retired; grossed up for withdrawal tax) → Roth
        basis. This prevents a purchase from driving brokerage negative while other
        accounts still hold money — the bug where a car/home down payment overdrew
        an empty brokerage into an ever-compounding negative balance despite a large
        401k. Any 401k draw accrues to ``purchase_taxable_wd`` so it flows into
        MAGI/IRMAA and the reported withdrawal (same flat-rate tax model as deficit
        funding). A genuine, all-accounts-exhausted shortfall is booked as negative
        brokerage (real insolvency), matching the previous last-resort behaviour.
        """
        if amount <= 0:
            return
        penalty_free = self._is_penalty_free(year)
        wd_rate = self._wd_rate(state)
        # Same pure waterfall engine as operating deficits, on the pre-growth
        # balances, in the purchase order (brokerage first). _available_sources
        # gates the 401k to 59½ and floors a negative brokerage at 0. Past 59½ the
        # whole Roth is qualified; before then only the basis is.
        roth_avail = state.roth_ira_balance if penalty_free else state.roth_vested_basis
        available = _available_sources(
            state.cash_buffer, state.uninvested_cash, state.retirement_balance,
            state.brokerage_balance, roth_avail, penalty_free,
        )
        reductions, taxable_wd, _tax, shortfall = _fund_deficit(
            available, _PURCHASE_ORDER, amount, wd_rate)

        # Apply the plan to state (brokerage via sell_brokerage so basis/gains stay
        # consistent; the 401k draw is grossed up inside _fund_deficit).
        if reductions["brokerage"] > 0:
            state.sell_brokerage(reductions["brokerage"])
        state.cash_buffer       -= reductions["cash_buffer"]
        state.uninvested_cash   -= reductions["uninvested_cash"]
        state.retirement_balance -= reductions["retirement_401k"]
        state.purchase_taxable_wd += taxable_wd
        roth_drawn = reductions["roth_basis"]
        if roth_drawn > 0:
            state.roth_ira_balance        = max(0.0, state.roth_ira_balance - roth_drawn)
            state.roth_contribution_basis = max(0.0, state.roth_contribution_basis - roth_drawn)
            state.roth_vested_basis       = max(0.0, state.roth_vested_basis - roth_drawn)
            state.purchase_roth_wd       += roth_drawn
        # Last resort — every account exhausted: book the shortfall as negative
        # brokerage (real insolvency), matching the operating-deficit behaviour.
        if shortfall > 1e-9:
            state.brokerage_balance -= shortfall

    def _finance_purchase(
        self, state: EngineState, nominal_price: float, nominal_down: float,
        rate: float, term_years: int, year: int,
    ) -> tuple[float, float]:
        """Fund ``nominal_down`` from the asset waterfall; return (principal, monthly).

        Single home for the "put money down, open a loan" step shared by first
        purchases, replacements, and kids' cars.
        """
        self._fund_purchase(state, nominal_down, year)
        principal = max(0.0, nominal_price - nominal_down)
        return principal, self._car_monthly_pi(principal, rate, term_years)

    def _cars(
        self, state: EngineState, year: int, inf_f: float
    ) -> tuple[float, float, float, float]:
        """Returns (annual_payment, purchase_cost, sale_proceeds, operating_cost)."""
        car = self._plan.car
        if not car:
            return 0.0, 0.0, 0.0, 0.0

        total_pmt, total_purchase, total_sale, total_operating = 0.0, 0.0, 0.0, 0.0

        for c in state.cars:
            # --- Replacement cycle ---
            if year == c["next_buy_year"]:
                proceeds = self._car_old_proceeds(state, car, year) * inf_f
                state.brokerage_balance += proceeds
                total_sale += proceeds

                nominal_down = car.down_payment * inf_f
                principal, monthly = self._finance_purchase(
                    state, car.car_price * inf_f, nominal_down,
                    car.loan_rate, car.loan_term_years, year)
                total_purchase += nominal_down
                c.update(loan_balance=principal, loan_year=1,
                         next_buy_year=year + car.replace_every_years, monthly_payment=monthly)

            # --- Annual loan payment ---
            total_pmt += _pay_loan_year(c, car.loan_rate, car.loan_term_years)

            # --- Operating cost (owning the car, independent of the loan) ---
            total_operating += car.annual_operating_cost_per_car * inf_f

        # --- Kids' first cars ---
        if car and car.kids_car:
            col = self._plan.college  # may be None; buy_at_age defaulting handles it
            kc  = car.kids_car
            # buy_at_age default: graduation age if college configured, else 16
            if kc.buy_at_age is not None:
                buy_age = kc.buy_at_age
            elif col is not None:
                buy_age = col.start_age + col.years_per_child  # graduation age
            else:
                buy_age = 16

            for child_idx, birth_year in enumerate(state.child_birth_years):
                child_age = year - birth_year
                # Buy car in exactly the graduation year
                if child_age == buy_age:
                    # Check not already bought for this child
                    already = any(l["child_idx"] == child_idx for l in state.kid_car_loans)
                    if not already:
                        nominal_price = kc.car_price * inf_f
                        down          = nominal_price * kc.down_payment_pct
                        principal, monthly_pmt = self._finance_purchase(
                            state, nominal_price, down, kc.loan_rate, kc.loan_term_years, year)
                        total_purchase += down
                        state.kid_car_loans.append({
                            "child_idx":     child_idx,
                            "loan_balance":  principal,
                            "loan_year":     1,
                            "monthly_payment": monthly_pmt,
                        })

            # Annual payments on active kid car loans
            for loan in state.kid_car_loans:
                total_pmt += _pay_loan_year(loan, kc.loan_rate, kc.loan_term_years)

        return total_pmt, total_purchase, total_sale, total_operating

    def _car_old_proceeds(
        self, state: EngineState, car: CarProfile, year: int
    ) -> float:
        """Today's dollars: sell old car for residual_value, or hand down to an age-eligible child."""
        if not state.child_birth_years:
            return car.residual_value
        if any((year - by) >= car.hand_down_age for by in state.child_birth_years):
            return 0.0
        return car.residual_value

    def _asset_growth(
        self,
        state: EngineState,
        year: int,
        mkt: float,
        hsa: float,
        k401: float,
        partner_k401: float,
        annual_529_save: float,
        drawdown_529: float,
        brokerage_earmark: float,
        breathing_room: float,
        roth_contrib: float = 0.0,
        roth_basis_available: float = 0.0,
        annual_expenses: float = 0.0,
        hsa_medical_paid: float = 0.0,
    ) -> _Growth:
        """Returns named growth result — see _Growth for field docs."""
        col = self._plan.college
        inv = self._plan.investments

        # Deposits made during the year earn a partial year of return under sub-annual
        # compounding; dep_f scales them (1.0 when compounding is annual). The starting
        # balance always grows by exactly (1 + rate) — see _deposit_growth_factor.
        period = inv.compounding_period_months
        dep_f  = _deposit_growth_factor(mkt, period)

        ret_bal  = state.retirement_balance * (1 + mkt) + (k401 + partner_k401) * dep_f
        # HSA grows, takes this year's contribution, then pays qualified medical
        # (capped at balance by the caller, so this stays >= 0).
        hsa_bal  = state.hsa_balance * (1 + mkt) + hsa * dep_f - hsa_medical_paid

        # Safer from glide_path_years before the oldest child starts college.
        near_college = col and state.child_birth_years and (
            year >= min(state.child_birth_years) + col.start_age - col.glide_path_years)
        r529_growth = (col.late_529_return if near_college else col.early_529_return) if col else mkt
        col529_bal = max(0.0,
            state.college_529_balance * (1 + r529_growth)
            + annual_529_save * _deposit_growth_factor(r529_growth, period) - drawdown_529
        )

        # --- Cash buffer ---
        # Target floor = N months of annual expenses held as liquid cash (0% return).
        # Buffer is topped up from breathing room BEFORE surplus is swept to brokerage.
        # Deficits drain the buffer first, then brokerage (or uninvested_cash).
        buffer_floor = annual_expenses * inv.cash_buffer_months / 12
        current_buf  = state.cash_buffer

        # --- Roth IRA balance (grows at market rate, basis tracks contributions) ---
        # The balance grows the deposit; the basis records dollars actually put in.
        roth_bal   = state.roth_ira_balance * (1 + mkt) + roth_contrib * dep_f
        roth_basis = state.roth_contribution_basis + roth_contrib

        brok_grown = state.brokerage_balance * (1 + mkt) + brokerage_earmark * dep_f
        # Partial-year growth on brokerage deposits is unrealized gain (basis is the
        # dollars deposited, value is deposit·dep_f); track it alongside balance growth.
        brok_deposit_gain = brokerage_earmark * (dep_f - 1.0)
        taxable_withdrawal = withdrawal_tax = brokerage_withdrawal = roth_withdrawal = 0.0

        if breathing_room >= 0:
            # Surplus: top up the cash buffer to its floor, then invest the rest.
            topup      = min(breathing_room, max(0.0, buffer_floor - current_buf))
            new_buffer = current_buf + topup
            investable = breathing_room - topup
            if inv.auto_invest_surplus:
                brok_bal   = brok_grown + investable * dep_f
                brok_deposit_gain += investable * (dep_f - 1.0)
                uninvested = 0.0
            else:
                brok_bal   = brok_grown
                uninvested = state.uninvested_cash + investable
        else:
            # Deficit: fund it from accounts in the configured order. Before
            # retirement the 401k/IRA is excluded (penalties) and the legacy order
            # applies; in retirement the 401k participates and is taxed as ordinary
            # income (grossed up) — see _fund_deficit / _withdrawal_order.
            penalty_free = self._is_penalty_free(year)
            order   = self._withdrawal_order(penalty_free)
            wd_rate = self._wd_rate(state)
            # Past 59½ the whole Roth (basis + earnings) is a qualified, tax-free
            # distribution; before then only the contribution basis is penalty-free,
            # so earnings stay locked.
            roth_avail = roth_bal if penalty_free else roth_basis_available
            available = _available_sources(current_buf, state.uninvested_cash, ret_bal,
                                           brok_grown, roth_avail, penalty_free)
            reductions, taxable_withdrawal, withdrawal_tax, shortfall = _fund_deficit(
                available, order, -breathing_room, wd_rate)

            new_buffer  = current_buf          - reductions["cash_buffer"]
            uninvested  = state.uninvested_cash - reductions["uninvested_cash"]
            ret_bal    -= reductions["retirement_401k"]
            roth_drawn  = reductions["roth_basis"]
            roth_withdrawal = roth_drawn
            roth_bal    = max(0.0, roth_bal   - roth_drawn)
            roth_basis  = max(0.0, roth_basis - roth_drawn)
            # Any deficit no source could cover shows as a negative brokerage
            # balance (insolvency), matching the previous last-resort behaviour.
            brokerage_withdrawal = reductions["brokerage"]
            brok_bal    = brok_grown - reductions["brokerage"] - shortfall

        # Track cumulative unrealized capital gains: market appreciation on the
        # starting balance, plus the partial-year growth earned by this year's
        # deposits (their basis is the dollars paid in). Contributions/withdrawals
        # otherwise move value and basis together, leaving gains untouched. Capped at
        # the balance so a large withdrawal effectively realizes gains.
        brok_gain = max(0.0, state.brokerage_balance) * mkt + brok_deposit_gain
        brokerage_gains = max(0.0, min(state.brokerage_gains + brok_gain, brok_bal))

        return _Growth(ret_bal, hsa_bal, col529_bal, brok_bal, uninvested, new_buffer,
                       roth_bal, roth_basis, brokerage_gains,
                       taxable_withdrawal, withdrawal_tax, brokerage_withdrawal,
                       roth_withdrawal)

    # ------------------------------------------------------------------ #
    # State advancement                                                    #
    # ------------------------------------------------------------------ #

    def _advance_state(
        self,
        state: EngineState,
        snap: YearlySnapshot,
        market_return: Optional[float] = None,
        inflation: Optional[float] = None,
        salary_growth: Optional[float] = None,
    ) -> None:
        p   = self._plan
        inv = p.investments
        inf = inflation if inflation is not None else inv.annual_inflation_rate

        # Salary real-growth plateau: once each person reaches salary_growth_peak_age,
        # real raises stop — nominal growth is capped at inflation minus the configured
        # real decline (and never lifted above the underlying rate). Needs a
        # RetirementProfile for age; without one, growth is unchanged.
        def _plateau(rate: float, partner: bool = False) -> float:
            age = self._age_in_year(snap.year + 1, partner)
            if age is not None and age >= inv.salary_growth_peak_age:
                return min(rate, inf - inv.salary_real_decline_rate)
            return rate
        sg  = _plateau(salary_growth if salary_growth is not None else inv.annual_salary_growth_rate)
        psg = _plateau(salary_growth if salary_growth is not None else inv.partner_salary_growth_rate, partner=True)

        if state.is_working:
            state.income_primary *= (1 + sg)
        if state.is_partner_working:
            state.income_partner *= (1 + psg)

        state.retirement_balance  = snap.retirement_balance
        state.brokerage_balance   = snap.brokerage_balance
        state.brokerage_gains     = snap.brokerage_gains
        state.hsa_balance         = snap.hsa_balance
        state.college_529_balance = snap.college_529_balance
        state.uninvested_cash       = snap.uninvested_cash
        state.cash_buffer           = snap.cash_buffer
        state.roth_ira_balance        = snap.roth_ira_balance
        state.pension_balance         = snap.pension_balance
        state.roth_contribution_basis  = snap.roth_contribution_basis
        # 5-year vesting queue: push this year's contribution, pop the one
        # that is now 5 years old (it becomes penalty-free next year).
        # We use a simple list as FIFO (max len 5).
        queue = list(state.roth_contrib_queue)
        queue.append(snap.annual_roth_contribution)
        if len(queue) >= 5:
            vesting_now = queue.pop(0)   # oldest contribution, now ≥5 yrs old
        else:
            vesting_now = 0.0
        state.roth_contrib_queue  = queue
        state.roth_vested_basis  += vesting_now
        # Advance cumulative inflation: multiply by this year's rate
        state.cumulative_inflation *= (1 + inf)
        # Healthcare compounds at its own fixed rate (not the sampled inflation).
        state.cumulative_healthcare_inflation *= (1 + p.investments.annual_healthcare_inflation_rate)
        state.business_equity     = snap.business_equity
        if biz := self._plan.business:   # today's dollars until the start year, then its own growth
            state.business_revenue *= 1 + (biz.revenue_growth_rate if snap.year >= biz.start_year else inf)

        if state.is_renting:
            state.monthly_rent *= (1 + p.housing.annual_rent_increase_rate)
        else:
            state.home_value = snap.home_value * (1 + p.investments.annual_home_appreciation_rate)
            self._advance_mortgage(state, snap)

    def _advance_mortgage(self, state: EngineState, snap: YearlySnapshot) -> None:
        mc = state.mortgage_calc
        if not mc or state.mortgage_balance <= 0:
            return
        amort  = state.amort_lookup
        offset = state.mortgage_year_offset
        myr    = snap.year - offset
        if myr in amort:
            state.mortgage_balance = amort[myr]
        elif amort and myr > max(amort):
            state.mortgage_balance = 0.0
        else:
            rate    = state.mortgage_interest_rate
            ann_int = state.mortgage_balance * rate
            ann_pi  = mc.monthly_pi_payment() * 12
            state.mortgage_balance = max(0.0, state.mortgage_balance - max(0.0, ann_pi - ann_int))

    # ------------------------------------------------------------------ #
    # Car helpers                                                          #
    # ------------------------------------------------------------------ #

    # Amortising-loan payment — shared with the mortgage engine.
    _car_monthly_pi = staticmethod(monthly_amortized_payment)