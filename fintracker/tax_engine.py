"""
Tax calculation engine.

Covers:
  - Federal income tax (progressive brackets)
  - Standard vs itemized deduction (mortgage interest + SALT, capped) — max of the two
  - FICA (Social Security + Medicare, including Additional Medicare Tax)
  - Net Investment Income Tax (3.8% NIIT) — see net_investment_income_tax()
  - State income tax for supported states
  - HSA, 401k, and 529 deduction effects
  - Long-term capital gains via the 0/15/20% brackets

Known omissions (intentionally not modeled):
  - Alternative Minimum Tax (AMT). Post-2018 exemptions are high enough that it
    rarely binds, and a faithful parallel-tax calc would add substantial complexity
    for little accuracy; deliberately left out. Revisit if the exemption sunsets.
  - The QBI W-2-wage / UBIA-property limits (the deduction's phase-out is modeled
    in projections._business, but those employer-level caps need inputs the model
    doesn't collect).

All federal amounts are for ``constants.TAX_YEAR``. Update them annually.
"""
from __future__ import annotations

from dataclasses import dataclass
from fintracker.finance_math import progressive_tax, marginal_rate_at
from fintracker.constants import (
    SS_WAGE_BASE, TAX_YEAR, salt_deduction_cap,
    NIIT_RATE, NIIT_THRESHOLD_SINGLE, NIIT_THRESHOLD_MFJ,
)
from fintracker.models import (
    FilingStatus, IncomeProfile, InvestmentProfile, StrategyToggles, State,
    by_filing_status,
)


# ---------------------------------------------------------------------------
# Federal bracket tables
# Format: list of (upper_bound, marginal_rate) tuples; last bound = infinity
# ---------------------------------------------------------------------------

_FEDERAL_BRACKETS: dict[FilingStatus, list[tuple[float, float]]] = {
    FilingStatus.SINGLE: [
        (12_800,  0.10),
        (52_025,  0.12),
        (109_125, 0.22),
        (208_325, 0.24),
        (264_550, 0.32),
        (661_375, 0.35),
        (float("inf"), 0.37),
    ],
    FilingStatus.MARRIED_FILING_JOINTLY: [
        (25_600,  0.10),
        (104_050, 0.12),
        (218_250, 0.22),
        (416_650, 0.24),
        (529_100, 0.32),
        (793_650, 0.35),
        (float("inf"), 0.37),
    ],
    FilingStatus.HEAD_OF_HOUSEHOLD: [
        (18_250,  0.10),
        (69_650,  0.12),
        (109_100, 0.22),
        (208_300, 0.24),
        (264_550, 0.32),
        (661_350, 0.35),
        (float("inf"), 0.37),
    ],
}

_STANDARD_DEDUCTIONS: dict[FilingStatus, float] = {
    FilingStatus.SINGLE: 16_600,
    FilingStatus.MARRIED_FILING_JOINTLY: 33_200,
    FilingStatus.HEAD_OF_HOUSEHOLD: 24_925,
}

# Long-term capital-gains bracket breakpoints: (top of 0% band, top of 15%
# band). Above the second figure the 20% rate applies. These are taxable-income
# thresholds — a long-term gain is taxed by where it *stacks on top of* ordinary
# taxable income. Like the ordinary brackets they are inflation-indexed each year.
_LTCG_BREAKPOINTS: dict[FilingStatus, tuple[float, float]] = {
    FilingStatus.SINGLE: (51_050, 563_200),
    FilingStatus.MARRIED_FILING_JOINTLY: (102_100, 633_600),
    FilingStatus.HEAD_OF_HOUSEHOLD: (68_350, 598_400),
}

# FICA constants
_SS_RATE = 0.062
_MEDICARE_RATE = 0.0145
_ADDITIONAL_MEDICARE_RATE = 0.009
_ADDITIONAL_MEDICARE_THRESHOLD_SINGLE = 200_000
_ADDITIONAL_MEDICARE_THRESHOLD_MFJ = 250_000

# ---------------------------------------------------------------------------
# State tax configurations
# ---------------------------------------------------------------------------

@dataclass
class _StateTaxConfig:
    """Minimal state tax descriptor."""
    name: str
    brackets: list[tuple[float, float]]   # (upper_bound, rate)  — empty = no tax
    standard_deduction_single: float = 0.0
    standard_deduction_mfj: float = 0.0
    # Some states don't allow 401k/HSA pre-tax treatment
    allows_401k_deduction: bool = True
    allows_hsa_deduction: bool = True
    allows_529_deduction: bool = False
    # GA-style: per-beneficiary 529 deduction cap
    per_beneficiary_529_deduction: float = 0.0
    # Expected yearly cut to every rate after 2026, down to lowest_rate
    yearly_rate_cut: float = 0.0
    lowest_rate: float = 0.0


_STATE_TAX_CONFIGS: dict[State, _StateTaxConfig] = {
    State.GEORGIA: _StateTaxConfig(
        # Flat 4.99% for 2026 (down from 5.19%), scheduled to fall 0.125pp/yr to 3.99%
        # if the state meets revenue targets. Assumes half that pace, as some years may miss.
        name="Georgia",
        brackets=[(float("inf"), 0.0499)],  # Flat 4.99% (2026)
        yearly_rate_cut=0.000625,
        lowest_rate=0.0399,
        standard_deduction_single=15_375,
        standard_deduction_mfj=30_750,
        allows_529_deduction=True,
        per_beneficiary_529_deduction=8_000,  # $4k single / $8k MFJ (as of 2024)
    ),
    State.CALIFORNIA: _StateTaxConfig(
        name="California",
        brackets=[
            (10_412,  0.01),
            (24_684,  0.02),
            (38_959,  0.04),
            (54_081,  0.06),
            (68_350,  0.08),
            (349_137, 0.093),
            (418_961, 0.103),
            (698_274, 0.113),
            (float("inf"), 0.123),
        ],
        standard_deduction_single=5_202,
        standard_deduction_mfj=10_404,
        allows_hsa_deduction=False,  # CA does not recognize HSA deduction
        allows_529_deduction=False,
    ),
    State.NEW_YORK: _StateTaxConfig(
        name="New York",
        brackets=[
            (17_150,  0.04),
            (23_600,  0.045),
            (27_900,  0.0525),
            (161_550, 0.0585),
            (323_200, 0.0625),
            (2_155_350, 0.0685),
            (5_000_000, 0.0965),
            (25_000_000, 0.103),
            (float("inf"), 0.109),
        ],
        standard_deduction_single=8_000,
        standard_deduction_mfj=16_050,
        allows_529_deduction=True,
        per_beneficiary_529_deduction=5_000,
    ),
    State.TEXAS: _StateTaxConfig(name="Texas", brackets=[]),   # No income tax
    State.FLORIDA: _StateTaxConfig(name="Florida", brackets=[]),
    State.WASHINGTON: _StateTaxConfig(name="Washington", brackets=[]),
    State.ILLINOIS: _StateTaxConfig(
        name="Illinois",
        brackets=[(float("inf"), 0.0495)],  # Flat 4.95%
        standard_deduction_single=0,
        standard_deduction_mfj=0,
        allows_529_deduction=True,
        per_beneficiary_529_deduction=10_000,
    ),
    State.NORTH_CAROLINA: _StateTaxConfig(
        name="North Carolina",
        brackets=[(float("inf"), 0.045)],
        standard_deduction_single=12_750,
        standard_deduction_mfj=25_500,
        allows_529_deduction=False,
    ),
    State.VIRGINIA: _StateTaxConfig(
        name="Virginia",
        brackets=[
            (3_000,  0.02),
            (5_000,  0.03),
            (17_000, 0.05),
            (float("inf"), 0.0575),
        ],
        standard_deduction_single=8_000,
        standard_deduction_mfj=16_000,
        allows_529_deduction=False,
    ),
    State.COLORADO: _StateTaxConfig(
        name="Colorado",
        brackets=[(float("inf"), 0.044)],
        standard_deduction_single=14_600,  # Piggybacks federal standard deduction
        standard_deduction_mfj=29_200,
        allows_529_deduction=True,
        per_beneficiary_529_deduction=20_000,
    ),
    # OTHER: configured dynamically
}


def state_display_name(state: State) -> str:
    """Human-readable state name for UI labels (e.g. 'Georgia', 'New York')."""
    cfg = _STATE_TAX_CONFIGS.get(state)
    if cfg:
        return cfg.name
    return "Custom flat rate" if state == State.OTHER else state.value


@dataclass
class DeductionInputs:
    """Itemizable deductions weighed against the standard deduction for one year.

    ``mortgage_interest`` is the year's deductible home-loan interest; ``property_tax``
    the year's real-estate tax. State/local income tax is added to property tax and
    the sum capped at the SALT limit inside the engine (the engine computes state
    income tax itself, so callers don't pass it). When itemizing beats the standard
    deduction the larger figure is used; otherwise nothing changes.
    """
    mortgage_interest: float = 0.0
    property_tax: float = 0.0


@dataclass
class TaxResult:
    """Full annual tax breakdown."""
    federal_income_tax: float
    social_security_tax: float
    medicare_tax: float
    additional_medicare_tax: float
    state_income_tax: float

    # Deductions applied
    hsa_deduction: float
    retirement_401k_deduction: float
    state_529_deduction: float

    # Derived
    @property
    def total_fica(self) -> float:
        return self.social_security_tax + self.medicare_tax + self.additional_medicare_tax

    @property
    def total_annual_tax(self) -> float:
        return self.federal_income_tax + self.total_fica + self.state_income_tax

    @property
    def total_monthly_tax(self) -> float:
        return self.total_annual_tax / 12

    @property
    def effective_rate(self) -> float:
        """Effective rate against FICA base (gross earned income)."""
        return 0.0  # Calculated in TaxEngine; placeholder here


# Progressive-bracket math lives in finance_math; kept under the historical
# module-private name so existing importers (and tests) are unaffected.
_apply_brackets = progressive_tax


def _scale_brackets(brackets: list[tuple[float, float]], factor: float) -> list[tuple[float, float]]:
    """Inflation-index bracket bounds by ``factor`` (rates unchanged; inf stays inf).

    Real IRS/state brackets re-index to inflation each year; scaling the table
    bounds by the projection year's cumulative inflation keeps a taxpayer in the
    same *real* bracket instead of creeping into higher nominal ones.
    """
    if factor == 1.0:
        return brackets
    return [(bound * factor, rate) for bound, rate in brackets]


def _state_brackets(config: _StateTaxConfig, tax_year: int) -> list[tuple[float, float]]:
    """The state's brackets with the rate cuts expected by ``tax_year``."""
    cut = config.yearly_rate_cut * max(0, tax_year - 2026)
    return [(bound, max(config.lowest_rate, rate - cut)) for bound, rate in config.brackets]


def _standard_deduction(filing_status: FilingStatus, inflation_factor: float = 1.0) -> float:
    """Inflation-indexed federal standard deduction for the filing status."""
    return _STANDARD_DEDUCTIONS.get(filing_status, 16_600) * inflation_factor


def ordinary_bracket_top(rate: float, filing_status: FilingStatus, inflation_factor: float = 1.0) -> float:
    """Gross ordinary income where the ``rate`` federal bracket ends (bound + std deduction), indexed."""
    brackets = _FEDERAL_BRACKETS.get(filing_status, _FEDERAL_BRACKETS[FilingStatus.SINGLE])
    top = next(bound for bound, r in brackets if r >= rate - 1e-9 or bound == float("inf"))
    return top * inflation_factor + _standard_deduction(filing_status, inflation_factor)


def _federal_deduction(filing_status: FilingStatus, state_income_tax: float,
                       deductions: DeductionInputs | None,
                       inflation_factor: float = 1.0, tax_year: int = TAX_YEAR) -> float:
    """The deduction a taxpayer actually takes: max(standard, itemized).

    Itemized = deductible mortgage interest + SALT, where SALT is state/local income
    tax plus property tax, up to that year's cap. With no
    itemizable deductions supplied this is just the standard deduction — unchanged
    from the standard-only model.
    """
    std = _standard_deduction(filing_status, inflation_factor)
    if deductions is None:
        return std
    salt = min(salt_deduction_cap(tax_year), state_income_tax + deductions.property_tax)
    itemized = deductions.mortgage_interest + salt
    return max(std, itemized)


def _federal_taxable_income(gross: float, filing_status: FilingStatus,
                            k401_deduction: float, hsa_deduction: float,
                            inflation_factor: float = 1.0,
                            deduction: float | None = None) -> float:
    """Ordinary federal taxable income: gross less pre-tax 401k/HSA and the
    deduction (standard by default, or the itemized figure when ``deduction`` is
    supplied). This is the base a long-term capital gain stacks on top of."""
    if deduction is None:
        deduction = _standard_deduction(filing_status, inflation_factor)
    return max(0.0, gross - k401_deduction - hsa_deduction - deduction)


def _federal_income_tax(gross: float, filing_status: FilingStatus,
                        k401_deduction: float, hsa_deduction: float,
                        inflation_factor: float = 1.0,
                        deduction: float | None = None) -> float:
    """Federal income tax after pre-tax 401k/HSA and the standard/itemized deduction.

    Brackets and the standard deduction are inflation-indexed by inflation_factor
    (1.0 = the base tax year). ``deduction`` overrides the standard deduction with
    an already-resolved itemized figure when itemizing wins.
    """
    fed_taxable = _federal_taxable_income(gross, filing_status, k401_deduction,
                                          hsa_deduction, inflation_factor, deduction)
    brackets = _FEDERAL_BRACKETS.get(filing_status, _FEDERAL_BRACKETS[FilingStatus.SINGLE])
    return _apply_brackets(fed_taxable, _scale_brackets(brackets, inflation_factor))


def _federal_ltcg_tax(gain: float, ordinary_taxable_income: float,
                      filing_status: FilingStatus, inflation_factor: float = 1.0) -> float:
    """Federal long-term capital-gains tax via the 0/15/20% brackets.

    The gain occupies the band ``[ordinary_taxable_income, ordinary_taxable_income +
    gain]``: the slice below the 0% top is untaxed, the slice up to the 15% top is
    15%, the rest is 20%. Breakpoints are inflation-indexed so a future-year nominal
    gain is measured against the same *real* thresholds — no forecasting of tax law.
    """
    if gain <= 0:
        return 0.0
    zero_top, fifteen_top = _LTCG_BREAKPOINTS.get(
        filing_status, _LTCG_BREAKPOINTS[FilingStatus.SINGLE])
    t0 = zero_top * inflation_factor
    t1 = fifteen_top * inflation_factor
    lo = max(0.0, ordinary_taxable_income)
    hi = lo + gain
    in_15 = max(0.0, min(hi, t1) - max(lo, t0))
    in_20 = max(0.0, hi - max(lo, t1))
    return in_15 * 0.15 + in_20 * 0.20


def _fica_taxes(earners: tuple[float, float], hsa_deduction: float,
                filing_status: FilingStatus,
                inflation_factor: float = 1.0) -> tuple[float, float, float]:
    """FICA: (social security, medicare, additional medicare). HSA is FICA-exempt.

    ``earners`` is (primary, spouse) pay; the HSA comes out of the primary's first.
    The Social Security wage base caps each earner separately and is inflation-indexed
    (it rises annually in reality); the Additional Medicare Tax threshold is NOT — it
    is fixed by statute and does not index.
    """
    wage_base = SS_WAGE_BASE * inflation_factor
    primary, spouse = earners[0] - hsa_deduction, earners[1]
    ss_base = min(max(0.0, primary), wage_base) + min(spouse + min(0.0, primary), wage_base)
    ss_tax = max(0.0, ss_base) * _SS_RATE

    medicare_base = max(0.0, primary + spouse)
    medicare_tax = medicare_base * _MEDICARE_RATE

    add_medicare_threshold = by_filing_status(
        filing_status,
        _ADDITIONAL_MEDICARE_THRESHOLD_SINGLE,
        _ADDITIONAL_MEDICARE_THRESHOLD_MFJ,
    )
    add_medicare_tax = max(0.0, medicare_base - add_medicare_threshold) * _ADDITIONAL_MEDICARE_RATE
    return ss_tax, medicare_tax, add_medicare_tax


def _state_income_tax(income: IncomeProfile, filing_status: FilingStatus, gross: float,
                      k401_deduction: float, hsa_deduction: float,
                      strategies: StrategyToggles, investments: InvestmentProfile,
                      num_children: int, inflation_factor: float = 1.0,
                      tax_year: int = TAX_YEAR) -> tuple[float, float]:
    """State income tax and the state 529 deduction applied: (state_tax, state_529_deduction).

    State brackets and standard deduction are inflation-indexed by inflation_factor.
    (Simplification: a few states don't index in reality; flat-tax states have no
    bounds to index.)
    """
    state = income.state
    if state == State.OTHER:
        state_tax = max(0.0, gross - k401_deduction - hsa_deduction) * income.other_state_flat_rate
        return state_tax, 0.0

    config = _STATE_TAX_CONFIGS.get(state)
    if config is None or not config.brackets:
        return 0.0, 0.0  # no state income tax

    state_std = by_filing_status(
        filing_status,
        config.standard_deduction_single,
        config.standard_deduction_mfj,
    ) * inflation_factor
    state_hsa = hsa_deduction if config.allows_hsa_deduction else 0.0
    state_401k = k401_deduction if config.allows_401k_deduction else 0.0

    if config.allows_529_deduction and strategies.use_529_state_deduction:
        state_529_deduction = min(
            investments.annual_529_contribution * num_children,
            config.per_beneficiary_529_deduction * num_children,
        )
    else:
        state_529_deduction = 0.0

    state_taxable = max(0.0, gross - state_401k - state_hsa - state_529_deduction - state_std)
    return _apply_brackets(state_taxable, _scale_brackets(_state_brackets(config, tax_year), inflation_factor)), state_529_deduction


class TaxEngine:
    """Stateless tax calculator.

    Usage::

        engine = TaxEngine()
        result = engine.calculate(income, investments, strategies, num_children=2)
    """

    def calculate(
        self,
        income: IncomeProfile,
        investments: InvestmentProfile,
        strategies: StrategyToggles,
        num_children: int = 0,
        filing_status_override: FilingStatus | None = None,
        gross_income_override: float | None = None,
        inflation_factor: float = 1.0,
        deductions: DeductionInputs | None = None,
        tax_year: int = TAX_YEAR,
    ) -> TaxResult:
        """Calculate full annual tax liability.

        Args:
            income: Income and filing configuration.
            investments: Contribution amounts used for deductions.
            strategies: Which strategies are active.
            num_children: Used for state 529 deduction calculation.
            filing_status_override: Override filing status (used in projections).
            gross_income_override: Override gross income (used in projections).
            inflation_factor: Cumulative price level vs the base tax year; scales
                brackets, standard deductions, and the SS wage base so nominal
                income in a future projection year is taxed against inflation-
                indexed thresholds (1.0 = base year; the default keeps single-year
                callers unchanged).
            deductions: Itemizable deductions (mortgage interest, property tax). When
                supplied and larger than the standard deduction, the federal tax
                itemizes; ``None`` (default) keeps the standard-deduction-only model.
            tax_year: Calendar year, for rules set by date (SALT cap, state rate cuts).
        """
        filing_status = filing_status_override or income.filing_status
        gross = gross_income_override if gross_income_override is not None else income.total_gross_income

        # --- Pre-tax deductions (used by federal and, where allowed, state) ---
        hsa_deduction = investments.annual_hsa_contribution if strategies.maximize_hsa else 0.0
        k401_deduction = investments.annual_401k_contribution if strategies.maximize_401k else 0.0

        # State tax first: it feeds the SALT component of the federal itemized
        # deduction (state income tax + property tax, capped at the SALT limit).
        state_tax, state_529_deduction = _state_income_tax(
            income, filing_status, gross, k401_deduction, hsa_deduction,
            strategies, investments, num_children, inflation_factor, tax_year,
        )
        fed_deduction = _federal_deduction(filing_status, state_tax, deductions, inflation_factor, tax_year)
        federal_tax = _federal_income_tax(gross, filing_status, k401_deduction, hsa_deduction,
                                          inflation_factor, deduction=fed_deduction)
        spouse = income.spouse_gross_annual_income
        ss_tax, medicare_tax, add_medicare_tax = _fica_taxes((gross - spouse, spouse), hsa_deduction,
                                                             filing_status, inflation_factor)

        return TaxResult(
            federal_income_tax=federal_tax,
            social_security_tax=ss_tax,
            medicare_tax=medicare_tax,
            additional_medicare_tax=add_medicare_tax,
            state_income_tax=state_tax,
            hsa_deduction=hsa_deduction,
            retirement_401k_deduction=k401_deduction,
            state_529_deduction=state_529_deduction,
        )

    def capital_gains_tax(
        self,
        gain: float,
        income: IncomeProfile,
        investments: InvestmentProfile,
        strategies: StrategyToggles,
        num_children: int = 0,
        filing_status_override: FilingStatus | None = None,
        gross_income_override: float | None = None,
        inflation_factor: float = 1.0,
        deductions: DeductionInputs | None = None,
        tax_year: int = TAX_YEAR,
    ) -> float:
        """Long-term capital-gains tax on ``gain``.

        Federal: the 0/15/20% brackets, with the gain stacked on top of ordinary
        federal taxable income (so a gain realized in a low-income year is taxed
        lightly, and a large lumpy gain still reaches 20% — both automatically).
        State: the gain is ordinary income in most states (incl. GA), so it is
        taxed at the state's marginal rate via the (gross + gain) − (gross)
        differential. All thresholds are inflation-indexed by ``inflation_factor``.
        """
        if gain <= 0:
            return 0.0
        filing_status = filing_status_override or income.filing_status
        gross = gross_income_override if gross_income_override is not None else income.total_gross_income
        hsa_deduction = investments.annual_hsa_contribution if strategies.maximize_hsa else 0.0
        k401_deduction = investments.annual_401k_contribution if strategies.maximize_401k else 0.0

        # State treats the gain as ordinary income: marginal tax = state tax on
        # (ordinary + gain) minus state tax on ordinary alone (the 529 deduction and
        # everything else cancel in the difference). State tax on ordinary income also
        # feeds the SALT slice of the federal itemized deduction used for stacking.
        state_base, _ = _state_income_tax(income, filing_status, gross, k401_deduction,
                                          hsa_deduction, strategies, investments,
                                          num_children, inflation_factor, tax_year)
        fed_deduction = _federal_deduction(filing_status, state_base, deductions, inflation_factor, tax_year)
        fed_ordinary = _federal_taxable_income(gross, filing_status, k401_deduction,
                                               hsa_deduction, inflation_factor,
                                               deduction=fed_deduction)
        federal = _federal_ltcg_tax(gain, fed_ordinary, filing_status, inflation_factor)
        state_with_gain, _ = _state_income_tax(income, filing_status, gross + gain, k401_deduction,
                                               hsa_deduction, strategies, investments,
                                               num_children, inflation_factor, tax_year)
        state = max(0.0, state_with_gain - state_base)
        return federal + state

    def net_investment_income_tax(
        self,
        magi: float,
        net_investment_income: float,
        filing_status: FilingStatus,
    ) -> float:
        """3.8% Net Investment Income Tax (IRC §1411).

        Charged on the *lesser* of net investment income (realized gains, dividends,
        interest) and the amount of MAGI above the filing-status threshold. The
        thresholds are statutory and NOT inflation-indexed (same treatment as the
        Additional Medicare Tax threshold), so no ``inflation_factor`` is taken.
        """
        if net_investment_income <= 0:
            return 0.0
        threshold = by_filing_status(filing_status, NIIT_THRESHOLD_SINGLE, NIIT_THRESHOLD_MFJ)
        excess = max(0.0, magi - threshold)
        return NIIT_RATE * min(net_investment_income, excess)

    def marginal_rate(
        self,
        income: IncomeProfile,
        investments: InvestmentProfile,
        strategies: StrategyToggles,
        filing_status_override: FilingStatus | None = None,
        gross_income_override: float | None = None,
    ) -> float:
        """Return the combined marginal federal + state rate (useful for strategy analysis)."""
        gross = gross_income_override if gross_income_override is not None else income.total_gross_income
        filing_status = filing_status_override or income.filing_status
        hsa_deduction = investments.annual_hsa_contribution if strategies.maximize_hsa else 0.0
        k401_deduction = investments.annual_401k_contribution if strategies.maximize_401k else 0.0
        std_deduction = _STANDARD_DEDUCTIONS.get(filing_status, 16_600)
        fed_taxable = max(0.0, gross - k401_deduction - hsa_deduction - std_deduction)

        brackets = _FEDERAL_BRACKETS.get(filing_status, _FEDERAL_BRACKETS[FilingStatus.SINGLE])
        fed_marginal = marginal_rate_at(fed_taxable, brackets)

        state = income.state
        state_marginal = 0.0
        if state != State.OTHER and state in _STATE_TAX_CONFIGS:
            state_marginal = marginal_rate_at(fed_taxable, _STATE_TAX_CONFIGS[state].brackets)

        return fed_marginal + state_marginal
