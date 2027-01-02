"""
IRS contribution limits and income thresholds for ``TAX_YEAR``.

Single source of truth for the limits that were previously duplicated across
``strategies.py`` and ``projections.py`` (and had already drifted — the 401k cap
was defined as both 23,000 and 30,500 in different modules).

Update these once per year, together with ``TAX_YEAR``; every engine reads from here and
moves them to other years by inflation.
"""
from __future__ import annotations

TAX_YEAR = 2027    # the year of every table here and in tax_engine


def tax_index(year: int, inflation_rate: float) -> float:
    """Factor that moves TAX_YEAR's thresholds and limits to ``year``'s prices."""
    return (1 + inflation_rate) ** (year - TAX_YEAR)


# --- HSA ---
HSA_LIMIT_SINGLE = 4_500
HSA_LIMIT_FAMILY = 9_000

# --- 401k / solo 401k ---
LIMIT_401K = 25_500            # elective deferral, under age 50
LIMIT_401K_CATCHUP = 34_000    # age 50+ (base + catch-up)
LIMIT_SOLO_401K = 75_000       # solo 401k / SEP combined owner limit


def limit_401k(age: int | None, factor: float = 1.0) -> float:
    """401k elective-deferral ceiling for a person of the given age, times ``factor`` (indexing).

    The catch-up ceiling applies at age 50+.  When ``age`` is ``None`` (no age
    information — e.g. a plan without a RetirementProfile) the catch-up ceiling
    is used: it is the most permissive legal cap and keeps age-agnostic plans
    unchanged.
    """
    return factor * (LIMIT_401K_CATCHUP if age is None or age >= 50 else LIMIT_401K)

def dollars_401k(setting: float, pay: float) -> float:
    """A 401k setting in dollars: up to 1 it is a share of pay (0.06 = 6%), above that it is dollars."""
    return setting * pay if setting <= 1 else setting

# --- Primary-residence capital-gains exclusion (IRC §121) ---
# Gain on the sale of a primary residence is excluded up to these amounts.
# NOT inflation-indexed in law (fixed since 1997), so they stay nominal — their
# real value erodes over a long projection, which is the correct behaviour.
HOME_SALE_EXCLUSION_SINGLE = 250_000
HOME_SALE_EXCLUSION_MFJ = 500_000

# --- Roth IRA ---
ROTH_IRA_LIMIT = 7_500                     # per person, per year
ROTH_PHASEOUT_SINGLE = (158_000, 173_000)  # MAGI phase-out (single/HoH)
ROTH_PHASEOUT_MFJ = (250_000, 260_000)     # MAGI phase-out (married filing jointly)

# --- Social Security wage base ---
# The 12.4% Social Security portion of FICA / self-employment tax stops at this
# wage base; the 2.9% Medicare portion continues on every dollar above it. Rises
# with average wages each year in reality, so callers inflation-index it.
SS_WAGE_BASE = 192_300

# --- Mortgage interest: deductible on this much home debt, single or joint. Permanent, not indexed. ---
MORTGAGE_INTEREST_DEBT_LIMIT = 750_000
# Rentals (not indexed): the building is deducted over 27.5 years, and that is taxed at up to 25% on sale.
DEPRECIATION_YEARS, RECAPTURE_RATE = 27.5, 0.25
RENTAL_LOSS_ALLOWANCE, RENTAL_LOSS_PHASEOUT = 25_000, (100_000, 150_000)   # offsets other income; phases out over MAGI

# --- SALT deduction cap ---
def salt_deduction_cap(tax_year: int) -> float:
    """State-and-local-tax deduction cap: $40,000 in 2025, up 1% a year through 2029, then a
    flat $10,000. (Not modeled: the 2025-2029 cap shrinks above about $500,000 of income.)"""
    return 40_000 * 1.01 ** (tax_year - 2025) if 2025 <= tax_year <= 2029 else 10_000

# --- Excess business loss limitation (IRC §461(l)) ---
# A pass-through business loss can offset only this much NON-business income (e.g.
# W-2 wages) in a single year; any excess becomes an NOL carryforward (not modelled
# here). UNLIKE the SALT/§121/NIIT caps, this one IS inflation-indexed each year
# (it was reset lower for 2026), so callers scale it by the projection year's
# cumulative inflation to keep a taxpayer in the same real cap.
EXCESS_BUSINESS_LOSS_LIMIT_SINGLE = 264_000
EXCESS_BUSINESS_LOSS_LIMIT_MFJ = 528_000

# --- Net Investment Income Tax (NIIT) ---
# 3.8% on the lesser of net investment income and the amount of MAGI above the
# threshold. Thresholds are statutory and NOT inflation-indexed (like the
# Additional Medicare Tax threshold).
NIIT_RATE = 0.038
NIIT_THRESHOLD_SINGLE = 200_000
NIIT_THRESHOLD_MFJ = 250_000

# --- Required minimum distributions (SECURE 2.0: from 73, or 75 if born 1960+) ---
# IRS Uniform Lifetime Table divisors for ages 73..120 (120+ uses the last).
RMD_TABLE_AGE = 73
RMD_DIVISORS = (26.5, 25.5, 24.6, 23.7, 22.9, 22.0, 21.1, 20.2, 19.4, 18.5, 17.7, 16.8, 16.0, 15.2, 14.4, 13.7, 12.9, 12.2,
                11.5, 10.8, 10.1, 9.5, 8.9, 8.4, 7.8, 7.3, 6.8, 6.4, 6.0, 5.6, 5.2, 4.9, 4.6, 4.3, 4.1, 3.9,
                3.7, 3.5, 3.4, 3.3, 3.1, 3.0, 2.9, 2.8, 2.7, 2.5, 2.3, 2.0)


# --- Medicare IRMAA ---
# Income-Related Monthly Adjustment Amount: a MAGI-tiered surcharge added on top
# of the base Medicare Part B + Part D premium, charged *per enrolled person*.
# Each tuple is (MAGI upper bound, annual surcharge per person). The surcharge is
# the annualised Part B + Part D adjustment for that bracket. The
# final bracket's bound is +inf. Thresholds are inflation-indexed by the caller,
# mirroring how the SSA re-indexes them each year.
_IRMAA_SURCHARGE_SINGLE: list[tuple[float, float]] = [
    (112_000,       0.0),
    (141_000,   1_189.20),   # Part B +$83.70/mo + Part D +$15.40/mo
    (177_000,   2_989.20),   # +$209.40/mo + $39.70/mo
    (212_000,   4_788.00),   # +$335.00/mo + $64.00/mo
    (500_000,   6_586.80),   # +$460.60/mo + $88.30/mo
    (float("inf"), 7_186.80),  # +$502.40/mo + $96.40/mo
]

# MFJ thresholds are double the single ones, except the top one (same surcharges).
_IRMAA_SURCHARGE_MFJ: list[tuple[float, float]] = [
    (750_000 if bound == 500_000 else bound * 2, surcharge)
    for bound, surcharge in _IRMAA_SURCHARGE_SINGLE
]


def irmaa_annual_surcharge(magi: float, is_married: bool,
                           inflation_factor: float = 1.0) -> float:
    """Annual IRMAA surcharge *per enrolled person* for a given MAGI.

    Returns the surcharge that sits on top of the base Medicare premium. Married
    filers use the doubled MFJ thresholds; the returned figure is still per
    person (a couple where both are enrolled pays it twice). ``inflation_factor``
    scales the bracket bounds to the projection year (1.0 = base year), so a
    retiree stays in the same *real* bracket instead of creeping upward.
    """
    table = _IRMAA_SURCHARGE_MFJ if is_married else _IRMAA_SURCHARGE_SINGLE
    for bound, surcharge in table:
        if magi <= bound * inflation_factor:
            return surcharge
    return table[-1][1]
