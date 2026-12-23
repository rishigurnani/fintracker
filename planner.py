"""
fintracker planner — what the plan needs you to do, one year at a time.
Run with:  streamlit run planner.py

It reads the same config/personal.yaml as app.py and never changes it. Ticks, comments and your own tasks are saved next to it.
"""
from __future__ import annotations

import pathlib
from datetime import date

import streamlit as st
import yaml

from fintracker.config import load_plan_or_sample
from fintracker.decisions import Decision, carried_over, own_tasks, plan_decisions, unused_deadlines
from fintracker.timeline import plan_notices, year_label

CONFIG = pathlib.Path(__file__).parent / "config"
SAVED = "personal_done.yaml"    # {decision id: date ticked, year: comment, "year tasks": tasks}; gitignored like personal.yaml


def _load() -> dict:
    path = CONFIG / SAVED
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}


def _save(entry, widget_key: str) -> None:
    """Store the widget's value under ``entry``: a tick as today's date, a comment as its text. Empty removes it."""
    saved, value = _load(), st.session_state[widget_key]
    saved.pop(entry, None)
    if value:
        saved[entry] = date.today() if value is True else value
    # sort_keys off: years and ids can't be compared with each other.
    (CONFIG / SAVED).write_text(yaml.safe_dump(saved, allow_unicode=True, sort_keys=False), encoding="utf-8")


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
    if d.kind != "watch":
        key = f"done_{d.id}"
        st.checkbox(title, value=d.id in done, key=key, on_change=_save, args=(d.id, key))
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

    done = _load()
    year = _pick_year(plan, sorted({d.year for d in decisions}), today)
    for key in unused_deadlines(plan, decisions):
        st.warning(f"The deadline for `{key}` in your YAML matches no decision. Check its name and year.")
    decisions += own_tasks(done)
    if year == today.year:
        for notice in plan_notices(plan, today):
            st.warning(notice)
        _group("Still open from earlier years", carried_over(decisions, done, today), done, today)

    shown = {kind: [d for d in decisions if d.year == year and d.kind == kind]
             for kind in ("task", "once", "yearly", "limit", "watch")}
    to_do = shown["task"] + shown["once"] + shown["yearly"] + shown["limit"]
    st.caption(f"{sum(d.id in done for d in to_do)} of {len(to_do)} done. Amounts are in {year} dollars.")
    st.text_area(f"Comments for {year}", value=done.get(year, ""), key=f"comment_{year}",
                 on_change=_save, args=(year, f"comment_{year}"))
    st.text_area(f"Your own tasks for {year}, one per line", value=done.get(f"{year} tasks", ""), key=f"tasks_{year}",
                 on_change=_save, args=(f"{year} tasks", f"tasks_{year}"),
                 placeholder=f"{year}-06-30 Call HR (the date is optional)")
    _group("Your tasks", shown["task"], done, today)
    _group("Decisions this year", shown["once"], done, today)
    _group("Every year", shown["yearly"], done, today)
    _group("Stay under", shown["limit"], done, today)
    _group("Watch for", shown["watch"], done, today)


if __name__ == "__main__":
    main()
