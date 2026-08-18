"""Natural-language date/time resolution for booking slots.

The LLM never does date arithmetic: relative expressions ("next Thursday",
"tomorrow at 2") are passed through verbatim and resolved here with
dateparser, anchored to an explicit RELATIVE_BASE ("now" in the user's
timezone) -- an LLM has no reliable notion of today and is bad at calendar
math. The user's browser timezone is captured at session init
(frontend -> `tz` query param -> graph state); parsing happens in that
zone, storage and transmission are UTC.
"""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import dateparser

from app.config import settings

# dateparser cannot parse "next <weekday>" (returns None), and voice users
# say it constantly. Rewriting to the bare weekday + PREFER_DATES_FROM
# "future" resolves to the coming one -- the right call for "next Thursday"
# said on a Friday, and an acceptable one mid-week (the agent reads the
# resolved date back, and the confirmation step re-states it).
_NEXT_WEEKDAY = re.compile(
    r"\bnext\s+((?:mon|tues|wednes|thurs|fri|satur|sun)day)\b", re.IGNORECASE
)

# A bare day of month, optionally ordinal, optionally followed by a time:
# "26th", "the 5th", "2nd at 11 am", "11". Anchored at both ends so
# anything carrying a month name, weekday or year falls through to
# dateparser untouched.
_BARE_DAY = re.compile(
    r"""^\s*(?:the\s+)?          # "the 5th"
        (\d{1,2})                # day of month
        (?:st|nd|rd|th)?         # optional ordinal suffix
        \s*
        (?:(?:at|,)\s*)?         # optional "at" / "," before a time
        (.*?)\s*$                # optional trailing time phrase
    """,
    re.IGNORECASE | re.VERBOSE,
)

# What may follow a bare day and still be a clock time we can splice back
# into the rewrite. Deliberately narrow: it keeps "26 August" and "5 2027"
# out of the rewrite (those are dateparser's job), and it excludes word
# forms like "morning" -- dateparser can't read "26 August 2026 at
# morning" either, so rewriting one would turn a clean failure into a
# silent None. Those fall through unchanged and the agent re-asks.
_TIME_TAIL = re.compile(r"^\d{1,2}(?::\d{2})?\s*(?:am|pm)$|^\d{1,2}:\d{2}$", re.IGNORECASE)


class AmbiguousDate(Exception):
    """A bare day of month whose next occurrence falls outside the booking
    window. Deliberately not resolved to a guess: the caller asks the
    patient which month they mean."""


def _rewrite_bare_day(expression: str, today: date, horizon_days: int) -> str | None:
    """Rewrite a bare day of month to an explicit day/month/year.

    dateparser gets this badly and silently wrong. Days 1-12 are read as
    *month* numbers with the day carried over from RELATIVE_BASE, so on
    2026-08-14 "the 5th" resolves to 2027-05-14 and "the 2nd" to
    2027-02-14 -- nine months out, no error. Days 13-31 survive only
    because they aren't valid months. Separately, PREFER_DATES_FROM
    "future" does not roll a bare day that has already passed this month
    into the next one, so "the 26th" said on the 28th lands two days in
    the past.

    Resolution is the next occurrence of that day: this month if it is
    still ahead, otherwise the first later month that actually has such a
    day ("the 31st" skips 30-day months). Returns None when the
    expression isn't a bare day, so everything else falls through
    unchanged.
    """
    match = _BARE_DAY.match(expression)
    if match is None:
        return None
    day = int(match.group(1))
    tail = match.group(2).strip()
    if not 1 <= day <= 31:
        return None
    if tail and not _TIME_TAIL.match(tail):
        return None  # "26 August", "5 2027" -- a real date, leave it alone

    year, month = today.year, today.month
    # 14 months is enough to clear any run of short months; the horizon
    # check below is what actually bounds the answer.
    for _ in range(14):
        if day <= calendar.monthrange(year, month)[1]:
            candidate = date(year, month, day)
            if candidate >= today:
                if candidate > today + timedelta(days=horizon_days):
                    # Only reachable at the window's edge (e.g. "the 14th"
                    # said on the 15th). Asking beats guessing.
                    raise AmbiguousDate(expression)
                rewritten = f"{day} {calendar.month_name[month]} {year}"
                return f"{rewritten} at {tail}" if tail else rewritten
        month += 1
        if month > 12:
            month, year = 1, year + 1
    return None


def resolve_timezone(user_tz: str | None) -> ZoneInfo:
    """The browser value is untrusted input -- fall back to the clinic zone
    on anything zoneinfo doesn't recognize."""
    if user_tz:
        try:
            return ZoneInfo(user_tz)
        except Exception:
            pass
    return ZoneInfo(settings.clinic_timezone)


def parse_when(
    expression: str,
    user_tz: str | None,
    relative_base: datetime | None = None,
    horizon_days: int | None = None,
) -> datetime | None:
    """Parse a natural-language or ISO date/time expression into a tz-aware
    datetime in the user's zone. Returns None when unparseable, and raises
    AmbiguousDate when a bare day of month could plausibly mean more than
    one month (the caller asks the patient rather than guessing).

    `relative_base` (naive, interpreted in the user's zone) exists for
    deterministic tests; production uses "now" in the user's zone.
    """
    tz = resolve_timezone(user_tz)
    base = relative_base if relative_base is not None else datetime.now(tz).replace(tzinfo=None)
    horizon = horizon_days if horizon_days is not None else settings.booking_max_horizon_days

    # Two pre-passes, both for expressions dateparser resolves wrongly
    # rather than not at all -- see each pattern's note above.
    rewritten = _rewrite_bare_day(expression, base.date(), horizon)
    if rewritten is None:
        rewritten = _NEXT_WEEKDAY.sub(r"\1", expression)

    return dateparser.parse(
        rewritten,
        settings={
            "TIMEZONE": str(tz),
            "RETURN_AS_TIMEZONE_AWARE": True,
            "PREFER_DATES_FROM": "future",
            "RELATIVE_BASE": base,
        },
    )


def to_utc_iso(dt: datetime) -> str:
    """Canonical wire/storage form: UTC ISO 8601."""
    return dt.astimezone(timezone.utc).isoformat()
