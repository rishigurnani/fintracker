"""
fintracker planner — what the plan needs you to do, one year at a time.
Run with:  streamlit run planner.py

View-only: it reads the same config/personal.yaml as app.py. Ticks are saved next to it.
"""
from __future__ import annotations

import pathlib
from datetime import date

import streamlit as st
import yaml

from fintracker.config import load_plan_or_sample
from fintracker.decisions import Decision, carried_over, plan_decisions, unused_deadlines
from fintracker.timeline import plan_notices, year_label

CONFIG = pathlib.Path(__file__).parent / "config"
DONE_PATH = CONFIG / "personal_done.yaml"    # {decision id: date ticked}; gitignored like personal.yaml


def _load_done() -> dict:
    return (yaml.safe_load(DONE_PATH.read_text()) or {}) if DONE_PATH.exists() else {}


def _save_tick(decision_id: str, widget_key: str) -> None:
    done = _load_done()
    if st.session_state[widget_key]:
        done[decision_id] = date.today()
    else:
        done.pop(decision_id, None)
    DONE_PATH.write_text(yaml.safe_dump(done, allow_unicode=True))


def _md(text: str) -> str:
    return text.replace("$", "\\$")   # a bare $ starts a formula


def _when(d: Decision, today: date) -> str:
    """The deadline line under a decision."""
    if not d.deadline:
        return ":red[Overdue]" if d.is_overdue(today) else ""
    days, day = (d.deadline.date - today).days, f"{d.deadline.date:%b} {d.deadline.date.day}, {d.deadline.date.year}"
    note = "overdue" if days < 0 else "today" if days == 0 else f"{days} day{'s' * (days != 1)} left" if days <= 90 else ""
    color = "red" if days < 0 else "orange" if days <= 90 else "blue"
    return f":{color}[**By {day}**{f' ({note})' if note else ''}] {d.deadline.reason}"


def _show(d: Decision, done: dict, today: date) -> None:
    title = _md(d.title) + (f" ({d.year})" if d.year < today.year else "")
    if d.kind in ("once", "yearly"):
        key = f"done_{d.id}"
        st.checkbox(title, value=d.id in done, key=key, on_change=_save_tick, args=(d.id, key))
    else:
        st.markdown(title)
    for line in filter(None, (d.detail, "" if d.id in done else _when(d, today))):
        st.caption(_md(line))


def _group(title: str, items: list[Decision], done: dict, today: date) -> None:
    if not items:
        return
    st.subheader(title)
    with st.container(border=True):
        # Dated items first, soonest at the top.
        for d in sorted(items, key=lambda d: d.deadline.date if d.deadline else date.max):
            _show(d, done, today)


def _pick_year(plan, years: list[int], today: date) -> int:
    """◀ year ▶. The arrows and the dropdown share one value."""
    st.session_state.setdefault("year", today.year)

    def step(by: int) -> None:
        st.session_state["year"] += by
    back, pick, forward = st.columns([1, 6, 1], vertical_alignment="bottom")
    year = pick.selectbox("Year", years, key="year", label_visibility="collapsed",
                          format_func=lambda y: year_label(plan, y - years[0] + 1, today))
    back.button("◀", on_click=step, args=(-1,), disabled=year == years[0], width="stretch", help="Previous year")
    forward.button("▶", on_click=step, args=(1,), disabled=year == years[-1], width="stretch", help="Next year")
    return year


def main() -> None:
    st.set_page_config(page_title="fintracker planner", page_icon="🗓️", layout="centered")
    st.title("What to do, year by year")
    today = date.today()
    try:
        plan = load_plan_or_sample(CONFIG / "personal.yaml")
        decisions = plan_decisions(plan, today)
    except Exception as e:
        st.error(f"Could not read your plan: {e}")
        st.stop()
    if not (CONFIG / "personal.yaml").exists():
        st.info("Showing the sample plan. Add config/personal.yaml to see your own.")

    done = _load_done()
    year = _pick_year(plan, sorted({d.year for d in decisions}), today)
    for key in unused_deadlines(plan, decisions):
        st.warning(f"The deadline for `{key}` in your YAML matches no decision. Check its name and year.")
    if year == today.year:
        for notice in plan_notices(plan, today):
            st.warning(notice)
        _group("Still open from earlier years", carried_over(decisions, done, today), done, today)

    shown = {kind: [d for d in decisions if d.year == year and d.kind == kind]
             for kind in ("once", "yearly", "limit", "watch")}
    to_do = shown["once"] + shown["yearly"]
    st.caption(f"{sum(d.id in done for d in to_do)} of {len(to_do)} done. Amounts are in {year} dollars.")
    _group("Decisions this year", shown["once"], done, today)
    _group("Every year", shown["yearly"], done, today)
    _group("Stay under", shown["limit"], done, today)
    _group("Watch for", shown["watch"], done, today)


if __name__ == "__main__":
    main()
