"""Smoke tests for the Streamlit UI (app.py).

Regression guard for the crash where ``build_sidebar`` constructed
``IncomeProfile()`` with no arguments when no config was loaded
(``st.session_state["loaded_plan"]`` unset / None) — e.g. a fresh clone with
no ``config/personal.yaml``. That raised
``TypeError: IncomeProfile.__init__() missing 1 required positional argument``
and took down the whole app on first load.
"""
import pathlib

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
APP_PATH = str(REPO_ROOT / "app.py")

SECTIONS = [
    "💵 Income", "🏠 Housing", "🌿 Lifestyle", "📊 Investments",
    "🎯 Strategies", "🚗 Car", "🏢 Business", "🗓️ Events", "🛟 Failsafes",
    "🏖️ Retirement", "🎓 College", "📅 Dates",
]

# Runs only build_sidebar() — skips the heavy Monte Carlo dashboard so the
# per-section sweep stays fast while still exercising every no-config fallback.
_SIDEBAR_ONLY = (
    "import sys\n"
    f"sys.path.insert(0, {REPO_ROOT.as_posix()!r})\n"
    "import app\n"
    "app.build_sidebar()\n"
)


def _errors(at):
    return [str(e.value) for e in at.exception]


def test_full_app_renders_without_config():
    """End-to-end: with no loaded plan the whole app must render, not crash."""
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.session_state["loaded_plan"] = None  # simulate: no personal.yaml present
    at.run()
    assert not at.exception, _errors(at)
    final_net_worth = next(m.value for m in at.markdown if ">Net Worth (" in m.value)
    assert "in today's $" in final_net_worth


@pytest.mark.parametrize("section", SECTIONS)
def test_sidebar_section_renders_without_config(section):
    """Each sidebar section builds from defaults (defaults is None) without error.

    Guards every ``_wd(None, ...)`` fallback and each ``_*_section`` helper.
    """
    at = AppTest.from_string(_SIDEBAR_ONLY, default_timeout=60)
    at.session_state["loaded_plan"] = None
    at.run()
    # Switch to the target section, keeping the no-config state on the re-run.
    at.sidebar.radio[0].set_value(section)
    at.session_state["loaded_plan"] = None
    at.run()
    assert not at.exception, _errors(at)


def test_failsafes_section_seeds_and_roundtrips_loaded_plan():
    """The Failsafes section renders a loaded failsafe and rebuilds it into the plan."""
    at = AppTest.from_string(_SIDEBAR_ONLY, default_timeout=60)
    at.run()  # first run establishes the app + widgets

    import sys, pathlib as _pl
    sys.path.insert(0, _pl.Path(__file__).resolve().parent.parent.as_posix())
    from tests.builders import make_plan
    from fintracker.models import Failsafe, FailsafeCondition, FailsafeAction

    fs = Failsafe(
        name="partner returns to work", match="any", delay_years=1, duration_years=5, once=True,
        conditions=[FailsafeCondition("brokerage_balance", "below", 100_000, True, 15, 30)],
        action=FailsafeAction(partner_income=100_000, present_value=True),
    )
    plan = make_plan()
    plan.failsafes = [fs]
    at.session_state["loaded_plan"] = plan
    at.sidebar.radio[0].set_value("🛟 Failsafes")
    at.run()
    assert not at.exception, _errors(at)

    rebuilt = at.session_state["loaded_plan"]
    assert len(rebuilt.failsafes) == 1
    got = rebuilt.failsafes[0]
    assert got.name == "partner returns to work"
    assert got.delay_years == 1 and got.duration_years == 5 and got.once is True
    assert got.conditions[0].metric == "brokerage_balance"
    assert got.conditions[0].threshold == 100_000
    assert got.conditions[0].start_year == 15 and got.conditions[0].end_year == 30
    assert got.action.partner_income == 100_000


def test_build_sidebar_returns_valid_plan_without_config():
    """The no-config path yields a usable FinancialPlan (income default applied)."""
    at = AppTest.from_string(_SIDEBAR_ONLY, default_timeout=60)
    at.session_state["loaded_plan"] = None
    at.run()
    assert not at.exception, _errors(at)
    plan = at.session_state["loaded_plan"]  # build_sidebar persists the plan
    assert plan is not None
    assert plan.income.gross_annual_income > 0


def test_app_shows_reminders_and_keeps_the_locked_plan_unshifted():
    """Banners render, and the shift never leaks into the plan the sidebar saves."""
    from datetime import date
    from fintracker.models import TimelineEvent
    from tests.builders import make_plan

    year = date.today().year
    plan = make_plan(birthday=date(1996, 5, 24), reference_year=year - 1, lock_to_reference=True,
                     balances_as_of=date(year - 1, 1, 1),
                     timeline_events=[TimelineEvent(1, "Wed", marriage=True, income_change=130_000), TimelineEvent(3, "Kid", new_child=True)])
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.session_state["loaded_plan"] = plan
    at.run()
    at.sidebar.radio[0].set_value("🗓️ Events").run()
    assert not at.exception, _errors(at)
    text = " ".join(w.value for w in at.warning)
    assert "Balances are from" in text and "Wed" in text
    assert any(f"Year 3 = {year + 1}, you turn" in c.value for c in at.caption)
    saved = at.session_state["loaded_plan"]
    assert [e.year for e in saved.timeline_events] == [1, 3] and saved.birthday == plan.birthday


def test_sections_keep_settings_when_visited():
    """Visiting a section must not change the settings it owns."""
    from fintracker.models import CarProfile, StrategyToggles, TimelineEvent
    from tests.builders import investments, make_plan, zero_lifestyle

    plan = make_plan(
        car=CarProfile(num_cars=2, next_purchase_years=[2, 12]), lifestyle=zero_lifestyle(pets_until_age=60),
        investments=investments(min_401k_pct=0.06, current_hsa_balance=5_000.0, current_529_balance=7_000.0), strategies=StrategyToggles(use_backdoor_roth=True),
        timeline_events=[TimelineEvent(3, "Raise", amounts={"annual_401k_contribution": 9_000.0})], costs_year=2026)
    at = AppTest.from_string(_SIDEBAR_ONLY, default_timeout=60)
    at.session_state["loaded_plan"] = plan
    at.run()
    for section in SECTIONS:
        at.sidebar.radio[0].set_value(section).run()
        assert not at.exception, _errors(at)
    saved = at.session_state["loaded_plan"]
    assert saved.car.next_purchase_years == [2, 12] and saved.lifestyle.pets_until_age == 60
    assert (saved.investments.current_hsa_balance, saved.investments.current_529_balance) == (5_000, 7_000)
    assert saved.investments.min_401k_pct == 0.06 and saved.investments.annual_roth_ira_contribution == 0
    assert saved.timeline_events[0].amounts == {"annual_401k_contribution": 9_000.0} and saved.costs_year == 2026


def _open(plan, section):
    at = AppTest.from_string(_SIDEBAR_ONLY, default_timeout=60)
    at.session_state["loaded_plan"] = plan
    at.run()
    at.sidebar.radio[0].set_value(section).run()
    assert not at.exception, _errors(at)
    return at


def _full_plan(**kw):
    from datetime import date
    from fintracker.models import CarProfile, CollegeProfile, KidCarProfile, RetirementProfile
    from tests.builders import home, make_plan
    return make_plan(**{"properties": [home(300_000, 60_000, 0.06), home(200_000, 40_000, 0.06, name="Cabin")], "car": CarProfile(kids_car=KidCarProfile()), "college": CollegeProfile(),
                        "retirement": RetirementProfile(), "birthday": date(1996, 5, 24), **kw})


@pytest.mark.parametrize("section, cls, part", [
    ("🏠 Housing", "Property1", lambda p: p.properties[1]), ("🏠 Housing", "Residence", lambda p: p.residence), ("🌿 Lifestyle", "LifestyleProfile", lambda p: p.lifestyle),
    ("📊 Investments", "InvestmentProfile", lambda p: p.investments), ("🎯 Strategies", "StrategyToggles", lambda p: p.strategies),
    ("🚗 Car", "KidCarProfile", lambda p: p.car.kids_car), ("🏖️ Retirement", "RetirementProfile", lambda p: p.retirement),
    ("🎓 College", "CollegeProfile", lambda p: p.college)])
def test_generated_inputs_save_what_is_typed(section, cls, part):
    at = _open(_full_plan(), section)
    keys = [w.key for w in at.number_input if (w.key or "").startswith(f"w_{cls}_")]
    assert keys
    typed = {}
    for i, key in enumerate(keys):
        box = at.number_input(key=key)
        typed[key.removeprefix(f"w_{cls}_")] = (box.label, 20 + i)
        box.set_value(20 + i)
    at.run()
    assert not at.exception, _errors(at)
    for name, (label, number) in typed.items():
        saved = getattr(part(at.session_state["loaded_plan"]), name)
        assert saved == pytest.approx(number / 100 if label.endswith("(%)") else number), name


def test_dates_update_ages_and_blank_birthday_is_explained():
    from datetime import date
    at = _open(_full_plan(), "📅 Dates")
    at.date_input(key="w_FinancialPlan_birthday").set_value(date(1990, 1, 1)).run()
    assert at.session_state["loaded_plan"].retirement.current_age == date.today().year - 1990
    at.date_input(key="w_FinancialPlan_birthday").set_value(None).run()
    assert not at.exception and "birthday" in at.error[0].value


def test_401k_percentage_and_dollars_both_survive_the_sidebar():
    from tests.builders import investments
    saved = lambda at: at.session_state["loaded_plan"].investments.annual_401k_contribution
    at = _open(_full_plan(investments=investments(annual_401k_contribution=0.0625)), "📊 Investments")
    assert at.radio(key="w_k401_mode").value == "% of salary" and saved(at) == 0.0625
    at.slider(key="w_k401_pct").set_value(40.0).run()
    at.run()
    assert saved(at) == 0.40                                   # kept even when the IRS limit applies
    at.radio(key="w_k401_mode").set_value("$ amount").run()
    at.number_input(key="w_k401_amt").set_value(9_000).run()
    assert saved(at) == 9_000 and not at.exception
    at = _open(at.session_state["loaded_plan"], "📊 Investments")
    assert at.radio(key="w_k401_mode").value == "$ amount" and saved(at) == 9_000


def test_partner_401k_is_kept_while_they_have_no_pay():
    from tests.builders import investments
    at = _open(_full_plan(investments=investments(partner_annual_401k_contribution=0.05)), "📊 Investments")
    assert at.session_state["loaded_plan"].investments.partner_annual_401k_contribution == 0.05


def test_event_picker_and_deadline_save():
    from datetime import date
    from fintracker.models import Deadline, TimelineEvent
    at = _open(_full_plan(timeline_events=[TimelineEvent(3, "Raise")]), "🗓️ Events")
    at.multiselect(key="w_ev_amounts_0").set_value(["annual_vacation"]).run()
    at.number_input(key="w_ev_0_annual_vacation").set_value(9_000.0)
    at.date_input(key="w_ev_due_0").set_value(date(2030, 1, 1)).run()
    event = at.session_state["loaded_plan"].timeline_events[0]
    assert event.amounts == {"annual_vacation": 9_000} and event.deadline == Deadline(date(2030, 1, 1))


def test_every_year_input_shows_its_calendar_year():
    from datetime import date
    from fintracker.models import BusinessProfile, CarProfile
    plan = _full_plan(business=BusinessProfile(start_year=12, sale_year=30), car=CarProfile(next_purchase_years=[2]),
                      reference_year=2026, lock_to_reference=True)
    captions = {c.value for s in ("🏢 Business", "🚗 Car") for c in _open(plan, s).caption}
    assert {"Year 12 = 2037, you turn 41", "Year 30 = 2055, you turn 59", "Year 2 = 2027, you turn 31"} <= captions


def test_unusual_values_survive_their_section():
    from fintracker.models import CarProfile, ChildcarePhase, ChildcareProfile, StrategyToggles
    from tests.builders import investments, zero_lifestyle
    phases = [ChildcarePhase(1, 6, 900.0)]
    plan = _full_plan(car=CarProfile(replace_every_years=9, loan_term_years=8, num_cars=4),
                      lifestyle=zero_lifestyle(childcare_profile=ChildcareProfile(phases), annual_pet_cost=700.0),
                      strategies=StrategyToggles(retirement_withdrawal_order=["brokerage", "retirement_401k"]),
                      investments=investments(taxable_dividend_yield=0.03, salary_growth_peak_age=50))
    at = _open(plan, "🚗 Car")
    for section in ("🌿 Lifestyle", "🎯 Strategies", "📊 Investments"):
        at.sidebar.radio[0].set_value(section).run()
        assert not at.exception, _errors(at)
    saved = at.session_state["loaded_plan"]
    assert (saved.car.replace_every_years, saved.car.loan_term_years, saved.car.num_cars) == (9, 8, 4)
    assert saved.lifestyle.childcare_profile.phases == phases and saved.lifestyle.annual_pet_cost == 700
    assert saved.strategies.retirement_withdrawal_order == ["brokerage", "retirement_401k"]
    assert (saved.investments.taxable_dividend_yield, saved.investments.salary_growth_peak_age) == (0.03, 50)


def test_properties_can_be_added_renamed_and_lived_in():
    from fintracker.models import TimelineEvent
    saved = lambda: at.session_state["loaded_plan"]
    at = _open(_full_plan(timeline_events=[TimelineEvent(5, "Buy cabin", buy="Cabin", move_to="Cabin")]), "🏠 Housing")
    at.text_input(key="w_Property1_name").set_value("Lake cabin").run()
    assert saved().properties[1].name == "Lake cabin"
    assert (saved().timeline_events[0].buy, saved().timeline_events[0].move_to) == ("Lake cabin", "Lake cabin")
    at.number_input(key="w_n_properties").set_value(3).run()
    assert [h.name for h in saved().properties] == ["Home", "Lake cabin", "Property 3"] and not at.exception
    at.selectbox(key="w_live_in_3").set_value(0).run()
    assert "bought" in at.error[0].value and not at.exception          # says what is missing
    at.number_input(key="w_Property0_bought").set_value(2020).run()
    assert saved().residence.live_in == "Home" and not at.error
    at.text_input(key="w_Property0_name").set_value("Bungalow").run()
    at.run()
    assert saved().residence.live_in == "Bungalow" and not at.error


def test_an_event_can_buy_sell_and_move():
    from fintracker.models import Residence
    from tests.builders import home
    at = _open(_full_plan(properties=[home(300_000, 60_000, 0.06, bought=2020), home(200_000, 40_000, 0.06, name="Cabin")],
                          residence=Residence("Home")), "🗓️ Events")
    at.sidebar.number_input[0].set_value(1).run()
    for key, value in (("sell", "Home"), ("buy", "Cabin"), ("move_to", "Cabin")):
        at.selectbox(key=f"w_ev_{key}_0").set_value(value)
    at.run()
    at.number_input(key="w_ev_seller_closing_cost_rate_0").set_value(5.0).run()
    event, = at.session_state["loaded_plan"].timeline_events
    assert (event.sell, event.buy, event.move_to, event.seller_closing_cost_rate) == ("Home", "Cabin", "Cabin", 0.05)
    at.selectbox(key="w_ev_buy_0").set_value(None).run()
    assert "moves you to Cabin" in at.error[0].value and not at.exception
